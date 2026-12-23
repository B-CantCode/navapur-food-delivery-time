"""Our own features: keys, kitchen queue, river route, and target encoding.

The pieces, in the order they are used:

1. add_key_columns   - text "keys" that name a restaurant, a rider, a drop hub, ...
2. queue_features    - how busy was this restaurant / rider / place just before the order?
3. river_features    - the route that goes around the river through a bridge
4. target_encode     - "what was the average delivery time for this key?" (safe version, no leaking)
5. make_context      - runs 1-3 once and keeps everything in one object

No model is trained in this file.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.model_selection import KFold

from dataset import START_DATE, basic_features, clean_vehicle, load_data

# Centre of the city, used to turn degrees into kilometres.
CITY_LAT, CITY_LON = 16.52, 75.04
KM_PER_DEGREE_LAT = 111.0
KM_PER_DEGREE_LON = 111 * np.cos(np.radians(CITY_LAT))


# ---------------------------------------------------------------------------
# 1. Keys
# ---------------------------------------------------------------------------
def cluster_points(lat_lon, radius_in_degrees, min_points):
    """Group GPS points that are close to each other. Returns one group number per point.

    -1 means "alone, not in any group". 0.001 degrees is about 100 metres.
    """
    return DBSCAN(eps=radius_in_degrees, min_samples=min_points).fit_predict(lat_lon)


def add_key_columns(df, vehicle_number, use_week_cycle):
    """Add text columns that name things. Same text = same thing.

    Returns two lists of key names:
      keys           - used for the average-delivery-time encoding
      pace_keys      - used for the "minutes per km" encoding
    """
    partner = df.partner.astype(str)
    restaurant_xy = df[['restaurant_lat', 'restaurant_lon']].values
    drop_xy = df[['drop_lat', 'drop_lon']].values
    vehicle = vehicle_number.astype(str)
    age = df.rider_age.fillna(-1).astype(str)       # a missing age becomes -1
    rating = df.rider_rating.astype(str)
    hour_block = (df.time.dt.hour // 3).astype(str)  # 8 blocks of 3 hours

    # --- restaurants and drop places
    df['rc'] = cluster_points(restaurant_xy, 0.001, 3)         # restaurant id (about 545 of them)
    df['dc'] = cluster_points(drop_xy, 0.001, 3)               # drop area id
    df['rcu'] = df.rc.astype(str) + df.cuisine                 # restaurant + cuisine
    df['rcup'] = df.rcu + partner
    df['dcp'] = df.dc.astype(str) + partner
    df['rcdc'] = df.rc.astype(str) + '_' + df.dc.astype(str)   # restaurant -> drop area

    # --- riders (we only know age, rating, vehicle and partner, so that is the "fingerprint")
    df['rider'] = age + '_' + rating + '_' + vehicle + '_' + partner
    df['rider2'] = age + '_' + vehicle + '_' + partner         # same, without the rating

    # --- time
    df['date'] = df.time.dt.strftime('%Y%m%d')
    df['dh'] = df.time.dt.strftime('%Y%m%d%H')                 # date + hour

    # --- coarse places (rounded GPS)
    df['d2'] = df.drop_lat.round(2).astype(str) + '_' + df.drop_lon.round(2).astype(str)   # about 1 km
    df['d3'] = df.drop_lat.round(3).astype(str) + '_' + df.drop_lon.round(3).astype(str)   # about 100 m
    df['pair'] = df.rcu + '|' + df.d2
    df['pair3'] = df.rcu + '|' + df.d3

    # --- keys that include the time of day
    df['rcu_hb'] = df.rcu + '|' + hour_block
    df['rider_hb'] = df.rider + '|' + hour_block

    # --- the 9-week rating cycle (a week number from 0 and its position inside the 9-week cycle)
    if use_week_cycle:
        df['week'] = ((df.time - START_DATE).dt.days // 7).astype(int)
        df['week_in_cycle'] = df.week % 9
        df['fp3'] = partner + '_' + vehicle + '_' + age
        df['fp3w9'] = df.fp3 + '|' + df.week_in_cycle.astype(str)
        df['fp4w9'] = df.rider + '|' + df.week_in_cycle.astype(str)

    # --- 15 big zones of the city, one for restaurants and one for drops
    zone_r = KMeans(15, n_init=3, random_state=0).fit_predict(restaurant_xy)
    zone_d = KMeans(15, n_init=3, random_state=0).fit_predict(drop_xy)
    df['zr'] = zone_r.astype(str)
    df['zd'] = zone_d.astype(str)
    df['zpair'] = df.zr + '>' + df.zd
    df['zpair_p'] = df.zpair + '|' + partner

    # --- tight drop hubs (about 30 m). A drop with no neighbour gets its own name from its GPS.
    hub = cluster_points(drop_xy, 0.0003, 2)
    own_name = 'n' + df.drop_lat.round(4).astype(str) + df.drop_lon.round(4).astype(str)
    hub_name = np.where(hub >= 0, hub.astype(str), own_name.values)
    df['dtight'] = pd.Series(hub_name, index=df.index).astype(str)
    print('tight drop hubs:', len(set(hub)) - 1, ' drops with no neighbour:', (hub < 0).sum())
    df['dtight_p'] = df.dtight + '|' + partner
    df['rcdt'] = df.rc.astype(str) + '|' + df.dtight
    df['rcudt'] = df.rcu + '|' + df.dtight

    # --- a finer restaurant id, used only for the kitchen queue
    restaurant_label = cluster_points(restaurant_xy, 0.0006, 5)
    df['rloc'] = pd.factorize(pd.Series(restaurant_label).astype(str))[0]

    keys = ['rc', 'rcu', 'rcup', 'dc', 'dcp', 'rider', 'rider2', 'date', 'dh', 'rcdc', 'd2', 'd3', 'pair',
            'pair3', 'rcu_hb', 'rider_hb', 'zr', 'zd', 'zpair', 'zpair_p', 'dtight', 'dtight_p', 'rcdt', 'rcudt']
    pace_keys = ['rider', 'rider2', 'rider_hb', 'rcu', 'dtight', 'rcdt']
    if use_week_cycle:
        keys += ['fp3w9', 'fp4w9']
        pace_keys += ['fp3w9', 'fp4w9']
    return keys, pace_keys


# ---------------------------------------------------------------------------
# 2. Kitchen queue
# ---------------------------------------------------------------------------
def queue_for_one_group(minutes, items, windows):
    """For one restaurant (or rider, or place): how busy was it before each order?

    `minutes` are the order times of this group, already sorted. `items` are the item counts.
    Returns a dict of arrays, one value per order of the group.
    """
    n = len(minutes)
    position = np.arange(n)
    items_so_far = np.concatenate([[0], np.cumsum(items)])
    result = {}

    # Orders (and items) that arrived in the last w minutes, for every window w.
    for w in windows:
        first_in_window = np.searchsorted(minutes, minutes - w, side='left')
        result[f'n{w}'] = position - first_in_window
        result[f'it{w}'] = items_so_far[position] - items_so_far[first_in_window]

    gaps = np.diff(minutes)
    result['gap'] = np.minimum(np.r_[999.0, gaps], 999)             # minutes since the previous order
    result['previt'] = np.r_[0, items[:-1]]                          # items of the previous order
    result['nextgap'] = np.r_[np.minimum(gaps, 999), 999.0]          # minutes until the next order

    # A queue that fades with time: every earlier order counts, but less and less (time scale 20 min).
    decayed = np.zeros(n)
    queue = 0.0
    for i in range(n):
        if i > 0:
            queue = queue * np.exp(-(minutes[i] - minutes[i - 1]) / 20.0) + items[i - 1]
        decayed[i] = queue
    result['decay'] = decayed
    return result


def queue_features(df, key_column, name, windows=(5, 10, 15, 30, 60, 120)):
    """Queue numbers for every order, grouped by `key_column` (e.g. the restaurant)."""
    n_rows = len(df)
    minutes_since_start = ((df.time - START_DATE).dt.total_seconds() / 60).values
    items_count = df.items_count.values.astype(float)

    # Empty columns, in a fixed order. 999 means "no other order".
    columns = {}
    for w in windows:
        columns[f'{name}_n{w}'] = np.zeros(n_rows)
    for w in windows:
        columns[f'{name}_it{w}'] = np.zeros(n_rows)
    columns[f'{name}_gap'] = np.full(n_rows, 999.0)
    columns[f'{name}_previt'] = np.zeros(n_rows)
    columns[f'{name}_nextgap'] = np.full(n_rows, 999.0)
    columns[f'{name}_decay'] = np.zeros(n_rows)

    row_numbers = pd.Series(np.arange(n_rows))
    for _, rows in row_numbers.groupby(df[key_column].values):
        rows = rows.values
        rows = rows[np.argsort(minutes_since_start[rows], kind='stable')]   # oldest order first
        numbers = queue_for_one_group(minutes_since_start[rows], items_count[rows], windows)
        for field, values in numbers.items():
            columns[f'{name}_{field}'][rows] = values
    return pd.DataFrame(columns, index=df.index)


def all_queue_features(df):
    """The four queues we use: restaurant, restaurant+cuisine, rider, 1-km drop area."""
    return pd.concat([
        queue_features(df, 'rloc', 'rq'),
        queue_features(df, 'rcu', 'rcq', windows=(10, 30, 60)),
        queue_features(df, 'rider', 'rdq', windows=(30, 120)),
        queue_features(df, 'd2', 'dq', windows=(30,)),
    ], axis=1)


# ---------------------------------------------------------------------------
# 3. River route
# ---------------------------------------------------------------------------
def river_features(df, vehicle_number, river_file):
    """If the river lies between restaurant and drop, the rider must pass a bridge.

    river_file holds the river line (klat, klon) and the latitude of the bridges (bl; this older, rougher river file lists four, the finer v4 line used by the physics stage has three).
    Returns a table of river features and the route length in km.
    """
    river = np.load(river_file)
    river_lat, river_lon, bridge_lat = river['klat'], river['klon'], river['bl']

    # Points in km from the city centre.
    rest_x = (df.restaurant_lon.values - CITY_LON) * KM_PER_DEGREE_LON
    rest_y = (df.restaurant_lat.values - CITY_LAT) * KM_PER_DEGREE_LAT
    drop_x = (df.drop_lon.values - CITY_LON) * KM_PER_DEGREE_LON
    drop_y = (df.drop_lat.values - CITY_LAT) * KM_PER_DEGREE_LAT
    straight = np.sqrt((rest_x - drop_x) ** 2 + (rest_y - drop_y) ** 2)

    # Longitude of the river at the latitude of the restaurant and of the drop.
    river_at_rest = np.interp(df.restaurant_lat.values, river_lat, river_lon)
    river_at_drop = np.interp(df.drop_lat.values, river_lat, river_lon)
    crosses = (df.restaurant_lon.values - river_at_rest) * (df.drop_lon.values - river_at_drop) < 0   # opposite sides

    # Route through each bridge = restaurant -> bridge + bridge -> drop. Take the shortest bridge.
    bridge_x = (np.interp(bridge_lat, river_lat, river_lon) - CITY_LON) * KM_PER_DEGREE_LON
    bridge_y = (bridge_lat - CITY_LAT) * KM_PER_DEGREE_LAT
    to_bridge = np.sqrt((rest_x[:, None] - bridge_x) ** 2 + (rest_y[:, None] - bridge_y) ** 2)
    from_bridge = np.sqrt((drop_x[:, None] - bridge_x) ** 2 + (drop_y[:, None] - bridge_y) ** 2)
    through_bridge = to_bridge + from_bridge

    route = np.where(crosses, through_bridge.min(1), straight)
    bridge_used = np.where(crosses, through_bridge.argmin(1) + 1, 0)      # 0 = no bridge needed

    out = pd.DataFrame(index=df.index)
    out['river_cross'] = crosses.astype(int)
    out['river_route'] = route
    out['river_detour'] = route - straight
    out['river_ratio'] = route / np.maximum(straight, 0.05)
    out['river_bridge'] = bridge_used
    out['river_rdist'] = (df.restaurant_lon.values - river_at_rest) * KM_PER_DEGREE_LON   # km from the river
    out['river_ddist'] = (df.drop_lon.values - river_at_drop) * KM_PER_DEGREE_LON
    out['river_pace_x_route'] = route * vehicle_number.values
    return out, route


# ---------------------------------------------------------------------------
# 4. Target encoding
# ---------------------------------------------------------------------------
def target_encode(keys_fit, target_fit, keys_apply, smoothing=10):
    """Average of the target for each key, pulled towards the overall average.

    The average is learned from (keys_fit, target_fit) and read out for keys_apply.
    A key that was seen n times gets weight n; the overall mean gets weight `smoothing`.
    So a key seen once or twice stays close to the overall mean.
    Returns the encoded values and how many times each key was seen.
    """
    totals = pd.DataFrame({'key': keys_fit, 'target': target_fit}).groupby('key').target.agg(['sum', 'count'])
    overall_mean = target_fit.mean()
    key_sum = pd.Series(keys_apply).map(totals['sum']).fillna(0).values
    key_count = pd.Series(keys_apply).map(totals['count']).fillna(0).values
    return (key_sum + smoothing * overall_mean) / (key_count + smoothing), key_count


def encode_out_of_fold(keys, target, fit_rows, apply_rows, inner_folds, seed):
    """Encode the `fit_rows` without leaking, and the `apply_rows` normally.

    A row must never be encoded using its own delivery time. So the fit rows are split in
    `inner_folds` parts, and each part is encoded from the other parts only.
    Returns (encoding for fit_rows, counts for fit_rows, encoding for apply_rows, counts for apply_rows).
    """
    encoded = np.zeros(len(fit_rows))
    counts = np.zeros(len(fit_rows))
    splitter = KFold(inner_folds, shuffle=True, random_state=seed)
    for part_a, part_b in splitter.split(fit_rows):
        encoded[part_b], counts[part_b] = target_encode(
            keys[fit_rows[part_a]], target[fit_rows[part_a]], keys[fit_rows[part_b]])
    applied, applied_counts = target_encode(keys[fit_rows], target[fit_rows], keys[apply_rows])
    return encoded, counts, applied, applied_counts


# ---------------------------------------------------------------------------
# 5. Everything in one object
# ---------------------------------------------------------------------------
class Context:
    """Holds the table with all our features and the helpers that need it.

    df          the full table (train rows and test rows)
    X           the numeric features that need no training labels
    y           delivery minutes (NaN for test rows)
    train_rows  row numbers of the train rows
    test_rows   row numbers of the test rows
    """

    def __init__(self, river_file, use_week_cycle):
        self.df = load_data()
        df = self.df
        self.X = basic_features(df)
        self.train_rows = np.where(df.is_train.values == 1)[0]
        self.test_rows = np.where(df.is_train.values == 0)[0]
        vehicle_number = self.X.veh

        self.keys, self.pace_keys = add_key_columns(df, vehicle_number, use_week_cycle)

        if use_week_cycle:
            self.X['w9'] = df.week_in_cycle.values
            self.X['sin_w9'] = np.sin(2 * np.pi * df.week.values / 9)
            self.X['cos_w9'] = np.cos(2 * np.pi * df.week.values / 9)

        self.X = pd.concat([self.X, all_queue_features(df)], axis=1)
        river, route = river_features(df, vehicle_number, river_file)
        self.X = pd.concat([self.X, river], axis=1)

        self.y = df.delivery_minutes.values
        # "Minutes per km" style target: delivery time divided by (route + 3 km).
        self.pace_target = self.y / (route + 3.0)

    def key_encodings(self, fit_rows, apply_rows, inner_folds=5, seed=1):
        """Average delivery time and counts for every key. Returns (table for fit_rows, table for apply_rows)."""
        for_fit = pd.DataFrame(index=fit_rows)
        for_apply = pd.DataFrame(index=apply_rows)
        for key in self.keys:
            values = self.df[key].values
            enc, cnt, app, app_cnt = encode_out_of_fold(values, self.y, fit_rows, apply_rows, inner_folds, seed)
            for_fit['te_' + key] = enc
            for_fit['n_' + key] = cnt
            for_apply['te_' + key] = app
            for_apply['n_' + key] = app_cnt
        return for_fit, for_apply

    def pace_encodings(self, fit_rows, apply_rows, inner_folds=5, seed=1):
        """Average "minutes per km" for the pace keys. Returns (table for fit_rows, table for apply_rows)."""
        for_fit = pd.DataFrame(index=fit_rows)
        for_apply = pd.DataFrame(index=apply_rows)
        for key in self.pace_keys:
            values = self.df[key].values
            enc, _, app, _ = encode_out_of_fold(values, self.pace_target, fit_rows, apply_rows, inner_folds, seed)
            for_fit['teq_' + key] = enc
            for_apply['teq_' + key] = app
        return for_fit, for_apply

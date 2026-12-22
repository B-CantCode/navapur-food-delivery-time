"""Stage 3: the "physics" model (ALS v5), and the boosted trees that learn its mistakes.

What the physics model says
---------------------------
A delivery time is built from simple parts that add up:

    minutes = restaurant prep time          (each restaurant has its own base time)
            + drop place time               (some drop hubs cost extra minutes)
            + queue effect * busy kitchen   (orders waiting at the restaurant)
            + item effect * number of items
            + cash effect  * paid in cash
            + partner effect                (partners A, B, C differ a bit)
            + road distance * pace * time-of-day factor * day factor

where  pace = vehicle pace + rider pace + (rider, rating) pace + (rider, rating, week-of-cycle) pace.

ALS ("alternating least squares") finds all these numbers: fix everything except one part,
fit that part, then move on to the next part. Repeat 12 times.
A "penalty" number pulls rarely-seen parts towards zero so that they do not over-fit.

What this file produces
-----------------------
  work/v49_features.npz   the table of features and ALS outputs (used by the hybrid model, stages 4 and 5)
  work/v49_models.npz     out-of-fold and test predictions of 4 boosted-tree models

Run (from the repo root):  python src/s3_v49_physics.py
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold

DATA_FOLDER = 'data'
RIVER_FILE = 'artifacts/river_model_v4.npz'

# City centre, used to turn degrees into kilometres.
CITY_LAT, CITY_LON = 16.52, 75.04
KM_PER_DEGREE_Y = 111.0
KM_PER_DEGREE_X = 111.0 * np.cos(np.radians(CITY_LAT))

# Vehicle and payment names -> small whole numbers.
VEHICLE_CODES = {
    'EV': 0, 'E-SCOOTER': 0, 'electric_scooter': 0,
    'Bike': 1, 'MOTORCYCLE': 1, 'motorcycle': 1,
    'Cycle': 2, 'BICYCLE': 2, 'bicycle': 2,
    'Scooty': 3, 'SCOOTER': 3, 'scooter': 3,
}
PAYMENT_CODES = {
    'CARD': 0, 'Card': 0, 'card': 0,
    'UPI': 1, 'upi': 1,
    'WALLET': 2, 'Wallet': 2, 'wallet': 2,
    'COD': 3, 'CASH_ON_DELIVERY': 3, 'cash': 3,
}
CASH_ON_DELIVERY = 3
N_DAYS = 120


def rmse(a, b):
    """Root mean squared error: the competition score (lower is better)."""
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ===========================================================================
# PART A. Build the table
# ===========================================================================
def read_tables():
    """Read train and test and stack them. Returns the table, the train minutes and the train size."""
    train = pd.read_csv(f'{DATA_FOLDER}/train.csv')
    test = pd.read_csv(f'{DATA_FOLDER}/test.csv')
    minutes = train['delivery_minutes'].values.astype(np.float64)
    df = pd.concat([train.drop(columns=['delivery_minutes']), test], ignore_index=True)
    return df, minutes, len(train)


def add_time_columns(df):
    """Find the partner, read the local time, and add hour, day, week and the 9-week cycle."""
    text = df['order_time']

    # Partner A: 28-01-2027 10:55    Partner C: 2026-12-25T06:20:40Z    everything else is partner B.
    df['partner'] = 1
    df.loc[text.str.match(r'^\d{2}-\d{2}-\d{4} \d{2}:\d{2}$'), 'partner'] = 0
    df.loc[text.str.match(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$'), 'partner'] = 2

    is_a = df['partner'] == 0
    is_b = df['partner'] == 1
    is_c = df['partner'] == 2
    time = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
    time[is_a] = pd.to_datetime(text[is_a], format='%d-%m-%Y %H:%M')
    time[is_b] = pd.to_datetime(text[is_b], format='%Y-%m-%d %H:%M:%S')
    time[is_c] = pd.to_datetime(text[is_c], format='%Y-%m-%dT%H:%M:%SZ') + pd.Timedelta(hours=5, minutes=30)   # UTC -> local

    df['ts'] = time.astype('int64') // 10 ** 9                 # seconds since 1970
    df['hour'] = time.dt.hour
    df['minute'] = time.dt.minute
    df['hour_f'] = df['hour'] + df['minute'] / 60.0
    df['dow'] = time.dt.dayofweek
    df['is_weekend'] = (df['dow'] >= 5).astype(np.int8)
    df['day_idx'] = (time.dt.normalize() - pd.Timestamp('2026-10-01')).dt.days
    df['dh'] = df['day_idx'] * 24 + df['hour']                  # a number for every (day, hour)

    # The 9-week (63-day) cycle of the riders' ratings.
    df['week_idx'] = (df['day_idx'] - df['day_idx'].min()) // 7
    df['week_mod_9'] = df['week_idx'] % 9                       # position inside the cycle: 0, 1, ..., 8
    df['sin_w9'] = np.sin(2.0 * np.pi * df['week_mod_9'] / 9.0)
    df['cos_w9'] = np.cos(2.0 * np.pi * df['week_mod_9'] / 9.0)
    df['t_days'] = (df['ts'] - df['ts'].min()) / 86400.0


def add_category_columns(df):
    """Turn vehicle, payment and cuisine names into numbers."""
    df['veh'] = df['rider_vehicle'].map(VEHICLE_CODES)
    df['pay'] = df['payment_method'].map(PAYMENT_CODES)
    df['is_cod'] = (df['pay'] == CASH_ON_DELIVERY).astype(np.float64)
    cuisine_numbers = {name: i for i, name in enumerate(sorted(df['cuisine'].unique()))}
    df['cuis'] = df['cuisine'].map(cuisine_numbers)


def add_km_coordinates(df):
    """Longitude/latitude -> kilometres from the city centre."""
    df['rx'] = (df['restaurant_lon'] - CITY_LON) * KM_PER_DEGREE_X
    df['ry'] = (df['restaurant_lat'] - CITY_LAT) * KM_PER_DEGREE_Y
    df['dx'] = (df['drop_lon'] - CITY_LON) * KM_PER_DEGREE_X
    df['dy'] = (df['drop_lat'] - CITY_LAT) * KM_PER_DEGREE_Y


def group_close_points(points, radius_km):
    """Give points that are within `radius_km` of each other (directly or through a chain) the same group number.

    Returns (number of groups, group number for every point).
    """
    close_pairs = cKDTree(points).query_pairs(r=radius_km, output_type='ndarray')
    n_points = len(points)
    if len(close_pairs) == 0:
        return n_points, np.arange(n_points)

    first = np.concatenate([close_pairs[:, 0], close_pairs[:, 1]])     # each pair, in both directions
    second = np.concatenate([close_pairs[:, 1], close_pairs[:, 0]])
    connected = csr_matrix((np.ones(len(first), dtype=np.int8), (first, second)), shape=(n_points, n_points))
    return connected_components(connected, directed=False)


def add_restaurant_ids(df):
    """A restaurant = points within 50 m that serve the same cuisine. Returns the number of restaurants."""
    restaurant_id = np.full(len(df), -1, dtype=np.int32)
    n_restaurants = 0

    for cuisine in df['cuis'].unique():
        rows = np.where(df['cuis'].values == cuisine)[0]
        points = df.iloc[rows][['rx', 'ry']].values
        n_groups, group = group_close_points(points, radius_km=0.05)
        restaurant_id[rows] = group + n_restaurants
        n_restaurants += n_groups

    df['rest_id'] = restaurant_id
    df['rest_cx'] = df.groupby('rest_id')['rx'].transform('mean')                     # centre of the restaurant
    df['rest_cy'] = df.groupby('rest_id')['ry'].transform('mean')
    df['rest_clat'] = df.groupby('rest_id')['restaurant_lat'].transform('mean')
    df['rest_clon'] = df.groupby('rest_id')['restaurant_lon'].transform('mean')
    df['rest_cnt'] = df.groupby('rest_id')['ts'].transform('count')                   # how many orders it has
    return n_restaurants


def add_drop_hub_ids(df):
    """A drop hub = drop points within 40 m of each other. Returns the number of hubs.

    To be fast we first round every drop to a 10 m grid, group the distinct grid points,
    and then give every order the group of its grid point.
    """
    grid_x = np.round(df['dx'].values / 0.01).astype(np.int32)
    grid_y = np.round(df['dy'].values / 0.01).astype(np.int32)
    grid_key = grid_x.astype(np.int64) * 100000 + grid_y.astype(np.int64)      # one number per grid point
    distinct_keys, which_key = np.unique(grid_key, return_inverse=True)

    distinct_x = (distinct_keys // 100000) * 0.01
    distinct_y = (distinct_keys % 100000) * 0.01
    n_hubs, hub_of_key = group_close_points(np.column_stack([distinct_x, distinct_y]), radius_km=0.04)

    df['drop_id'] = hub_of_key[which_key].astype(np.int32)
    df['drop_cx'] = df.groupby('drop_id')['dx'].transform('mean')
    df['drop_cy'] = df.groupby('drop_id')['dy'].transform('mean')
    df['drop_clat'] = df.groupby('drop_id')['drop_lat'].transform('mean')
    df['drop_clon'] = df.groupby('drop_id')['drop_lon'].transform('mean')
    df['drop_cnt'] = df.groupby('drop_id')['ts'].transform('count')
    df['dist_km'] = np.sqrt((df['drop_cx'] - df['rest_cx']) ** 2 + (df['drop_cy'] - df['rest_cy']) ** 2)
    return n_hubs


def add_kitchen_queue(df):
    """How busy was the restaurant just before each order?

    The orders of one restaurant are put in time order. Then, for every order we compute:
      rest_exp_15m / 30m   a queue that fades with time (every earlier order counts 1, but less and less)
      rest_exp_it_15m      the same, but counting items instead of orders
      rest_prev_15m / 30m  how many orders came in the previous 15 / 30 minutes
      rest_next_15m        how many orders come in the next 15 minutes
      rest_dt_prev / next  minutes since the previous order / until the next one (log scale)
    """
    in_order = df[['rest_id', 'ts', 'items_count']].sort_values(['rest_id', 'ts']).reset_index()
    seconds = in_order['ts'].values
    restaurant = in_order['rest_id'].values
    items = in_order['items_count'].values
    original_row = in_order['index'].values       # where each sorted row lives in df
    n = len(df)

    # These arrays are float32 on purpose: the numbers we keep are the float32 ones.
    exp_15 = np.zeros(n, dtype=np.float32)
    exp_30 = np.zeros(n, dtype=np.float32)
    exp_items_15 = np.zeros(n, dtype=np.float32)
    prev_15 = np.zeros(n, dtype=np.float32)
    prev_30 = np.zeros(n, dtype=np.float32)
    next_15 = np.zeros(n, dtype=np.float32)
    minutes_since_prev = np.full(n, 9999.0, dtype=np.float32)
    minutes_to_next = np.full(n, 9999.0, dtype=np.float32)

    for i in range(n):
        here = original_row[i]

        # Look backwards: the previous order of the same restaurant.
        if i > 0 and restaurant[i] == restaurant[i - 1]:
            before = original_row[i - 1]
            gap = seconds[i] - seconds[i - 1]
            minutes_since_prev[here] = gap / 60.0
            exp_15[here] = (exp_15[before] + 1.0) * np.exp(-gap / 900.0)
            exp_30[here] = (exp_30[before] + 1.0) * np.exp(-gap / 1800.0)
            exp_items_15[here] = (exp_items_15[before] + items[i - 1]) * np.exp(-gap / 900.0)

            # Count the orders in the previous 30 minutes (and the previous 15).
            count_15, count_30 = 0, 0
            j = i - 1
            while j >= 0 and restaurant[j] == restaurant[i] and seconds[i] - seconds[j] <= 1800:
                count_30 += 1
                if seconds[i] - seconds[j] <= 900:
                    count_15 += 1
                j -= 1
            prev_15[here] = count_15
            prev_30[here] = count_30

        # Look forwards: the next order of the same restaurant.
        if i < n - 1 and restaurant[i] == restaurant[i + 1]:
            minutes_to_next[here] = (seconds[i + 1] - seconds[i]) / 60.0
            count_15 = 0
            j = i + 1
            while j < n and restaurant[j] == restaurant[i] and seconds[j] - seconds[i] <= 900:
                count_15 += 1
                j += 1
            next_15[here] = count_15

    df['rest_exp_15m'] = exp_15
    df['rest_exp_30m'] = exp_30
    df['rest_exp_it_15m'] = exp_items_15
    df['rest_prev_15m'] = prev_15
    df['rest_prev_30m'] = prev_30
    df['rest_next_15m'] = next_15
    df['rest_dt_prev'] = np.log1p(np.clip(minutes_since_prev, 0, 1000))
    df['rest_dt_next'] = np.log1p(np.clip(minutes_to_next, 0, 1000))


def add_city_busyness(df):
    """How many orders the whole city had within 30 / 60 minutes of this order (before and after)."""
    all_seconds = np.sort(df['ts'].values)
    now = df['ts'].values
    for minutes, name in [(30, 'city_pm_30m'), (60, 'city_pm_60m')]:
        window = minutes * 60
        df[name] = np.searchsorted(all_seconds, now + window, 'right') - np.searchsorted(all_seconds, now - window, 'left')
    df['dh_cnt'] = df.groupby('dh')['ts'].transform('count')       # orders in the same (day, hour)


def add_rider_ids(df):
    """Riders are not named in the data, so we build a "fingerprint" from what we can see.

    rider_sig        partner + vehicle + age
    rider_sig_rat    ... + rating
    rsr_w9           ... + week position in the 9-week cycle
    """
    age = df['rider_age'].fillna(-1).astype(int).astype(str)
    df['rider_sig'] = df['partner'].astype(str) + '_' + df['veh'].astype(str) + '_' + age
    df['rider_sig_id'] = pd.factorize(df['rider_sig'])[0].astype(np.int32)

    df['rider_sig_rat'] = df['rider_sig'] + '_' + df['rider_rating'].round(2).astype(str)
    df['rider_sig_rat_id'] = pd.factorize(df['rider_sig_rat'])[0].astype(np.int32)

    df['rider_sig_rat_w9'] = df['rider_sig_rat'] + '_w' + df['week_mod_9'].astype(str)
    df['rsr_w9_id'] = pd.factorize(df['rider_sig_rat_w9'])[0].astype(np.int32)
    df['rsr_w9_cnt'] = df.groupby('rsr_w9_id')['ts'].transform('count')


def add_river_columns(df):
    """Add the river route. The river has 3 bridges here; a trip across it must pass one."""
    river = np.load(RIVER_FILE)
    river_lat, river_lon = river['rlat_knots'], river['knot_lons']          # the river line (82 points)
    bridge_lat, bridge_lon = river['bridge_lats'], river['bridge_lons']
    bridge_x = (bridge_lon - CITY_LON) * KM_PER_DEGREE_X
    bridge_y = (bridge_lat - CITY_LAT) * KM_PER_DEGREE_Y

    # Which side of the river are the restaurant and the drop? (> 0 means east of the river)
    rest_side = df['rest_clon'].values - np.interp(df['rest_clat'].values, river_lat, river_lon)
    drop_side = df['drop_clon'].values - np.interp(df['drop_clat'].values, river_lat, river_lon)
    crosses = (rest_side > 0) != (drop_side > 0)

    # Length of the trip through each bridge: restaurant -> bridge -> drop.
    rest_x, rest_y = df['rest_cx'].values[:, None], df['rest_cy'].values[:, None]
    drop_x, drop_y = df['drop_cx'].values[:, None], df['drop_cy'].values[:, None]
    through_bridge = (
        np.sqrt((rest_x - bridge_x[None, :]) ** 2 + (rest_y - bridge_y[None, :]) ** 2)
        + np.sqrt((drop_x - bridge_x[None, :]) ** 2 + (drop_y - bridge_y[None, :]) ** 2)
    )
    best_two = np.sort(through_bridge, axis=1)

    df['cross_river'] = crosses.astype(np.int8)
    df['road_dist_km'] = np.where(crosses, through_bridge.min(axis=1), df['dist_km'].values)
    df['detour_km'] = df['road_dist_km'] - df['dist_km']
    df['bridge_gap_km'] = np.where(crosses, best_two[:, 1] - best_two[:, 0], 0.0)    # best bridge vs second best
    df['bridge_id'] = np.where(crosses, through_bridge.argmin(axis=1) + 1, 0).astype(np.int8)
    df['bridge_dir'] = np.where(crosses, np.where(rest_side > 0, 1, -1), 0).astype(np.int8)
    df['s_rest_river'] = rest_side * KM_PER_DEGREE_X                                   # km from the river
    df['s_drop_river'] = drop_side * KM_PER_DEGREE_X
    df['min_s_river'] = np.minimum(np.abs(df['s_rest_river']), np.abs(df['s_drop_river']))
    df['angle_rad'] = np.arctan2(df['drop_cy'] - df['rest_cy'], df['drop_cx'] - df['rest_cx'])
    for b in range(3):
        df[f'd_rest_to_b{b + 1}'] = np.sqrt((df['rest_cx'] - bridge_x[b]) ** 2 + (df['rest_cy'] - bridge_y[b]) ** 2)
        df[f'd_drop_to_b{b + 1}'] = np.sqrt((df['drop_cx'] - bridge_x[b]) ** 2 + (df['drop_cy'] - bridge_y[b]) ** 2)


def build_table():
    """Run all the steps of part A. Returns the table, train minutes, train size, #restaurants, #hubs."""
    df, minutes, n_train = read_tables()
    add_time_columns(df)
    add_category_columns(df)
    add_km_coordinates(df)
    n_restaurants = add_restaurant_ids(df)
    n_hubs = add_drop_hub_ids(df)
    add_kitchen_queue(df)
    add_city_busyness(df)
    add_rider_ids(df)
    add_river_columns(df)
    return df, minutes, n_train, n_restaurants, n_hubs


# ===========================================================================
# PART B. The physics model (ALS)
# ===========================================================================
class Orders:
    """The columns the physics model needs, for a chosen set of rows. Short names keep the formulas short."""

    def __init__(self, df, rows):
        self.restaurant = df['rest_id'].values[rows]
        self.drop_hub = df['drop_id'].values[rows]
        self.day = df['day_idx'].values[rows]
        self.hour = df['hour'].values[rows]
        self.vehicle = df['veh'].values[rows]
        self.road_km = df['road_dist_km'].values[rows]
        self.rider = df['rider_sig_id'].values[rows]
        self.rider_rating = df['rider_sig_rat_id'].values[rows]
        self.rider_week = df['rsr_w9_id'].values[rows]
        self.queue = df['rest_exp_15m'].values[rows]
        self.items = df['items_count'].values[rows]
        self.partner = df['partner'].values[rows]
        self.cash = df['is_cod'].values[rows]


def pace_per_group(group, n_groups, distance_in_time, left_over, penalty):
    """Best "extra pace" for each group: a ridge regression on the minutes that are still unexplained.

    For each group g:  pace[g] = sum(distance * left_over) / (sum(distance**2) + penalty), kept between -5 and 8.
    A big penalty pulls the pace towards 0 (for groups with only a few orders).
    """
    top = np.bincount(group, weights=distance_in_time * left_over, minlength=n_groups)
    bottom = np.bincount(group, weights=distance_in_time ** 2, minlength=n_groups) + penalty
    return np.clip(top / bottom, -5.0, 8.0)


def fit_physics_model(df, learn_rows, minutes, sizes, n_iter=12, drop_penalty=10.0, week_penalty=250.0):
    """Fit all the parts of the physics model on `learn_rows`. Returns a dict with the fitted numbers."""
    o = Orders(df, learn_rows)
    n_rest, n_drop, n_rider, n_rider_rating, n_rider_week = sizes

    # Starting values.
    restaurant_time = np.full(n_rest, 14.0)
    drop_time = np.zeros(n_drop)
    vehicle_pace = np.array([6.0, 4.3, 8.5, 5.1])           # minutes per km, per vehicle
    rider_pace = np.zeros(n_rider)
    rider_rating_pace = np.zeros(n_rider_rating)
    rider_week_pace = np.zeros(n_rider_week)
    hour_factor = np.ones(24)
    day_factor = np.ones(N_DAYS)
    queue_effect, item_effect, cash_effect = 4.5, 1.1, 1.5
    partner_effect = np.zeros(3)

    for _ in range(n_iter):
        time_factor = hour_factor[o.hour] * day_factor[o.day]
        pace = vehicle_pace[o.vehicle] + rider_pace[o.rider] + rider_rating_pace[o.rider_rating] + rider_week_pace[o.rider_week]
        travel = o.road_km * pace * time_factor

        # 1. Restaurant time: what is left after everything else, averaged per restaurant.
        #    (the +42.0 and +3.0 pull restaurants with few orders towards 14 minutes)
        left = minutes - travel - queue_effect * o.queue - item_effect * o.items - cash_effect * o.cash \
            - partner_effect[o.partner] - drop_time[o.drop_hub]
        restaurant_time = (np.bincount(o.restaurant, weights=left, minlength=n_rest) + 42.0) \
            / (np.bincount(o.restaurant, minlength=n_rest) + 3.0)

        # 2. Drop hub time, the same way (the penalty pulls rare hubs towards 0).
        left = minutes - travel - restaurant_time[o.restaurant] - queue_effect * o.queue - item_effect * o.items \
            - cash_effect * o.cash - partner_effect[o.partner]
        drop_time = np.bincount(o.drop_hub, weights=left, minlength=n_drop) \
            / (np.bincount(o.drop_hub, minlength=n_drop) + drop_penalty)

        # 3. Queue, items and cash: three single numbers, each fitted on what the others leave.
        left_for_effects = minutes - travel - restaurant_time[o.restaurant] - drop_time[o.drop_hub]
        queue_effect = np.clip(np.sum(o.queue * (left_for_effects - item_effect * o.items - cash_effect * o.cash - partner_effect[o.partner])) / (np.sum(o.queue ** 2) + 10.0), 0.0, 10.0)
        item_effect = np.clip(np.sum(o.items * (left_for_effects - queue_effect * o.queue - cash_effect * o.cash - partner_effect[o.partner])) / (np.sum(o.items ** 2) + 10.0), 0.0, 5.0)
        cash_effect = np.clip(np.sum(o.cash * (left_for_effects - queue_effect * o.queue - item_effect * o.items - partner_effect[o.partner])) / (np.sum(o.cash ** 2) + 10.0), -2.0, 6.0)

        # 4. Partner effect: average of what is left, per partner, centred so that they sum to 0.
        for partner in range(3):
            is_partner = o.partner == partner
            partner_effect[partner] = np.mean(
                left_for_effects[is_partner] - queue_effect * o.queue[is_partner]
                - item_effect * o.items[is_partner] - cash_effect * o.cash[is_partner])
        partner_effect -= partner_effect.mean()

        # 5. Paces. "distance in time" = road km * time factor. Fit the vehicle pace first,
        #    then the rider pace on what is left, then the (rider, rating) pace, then the week pace.
        left = minutes - restaurant_time[o.restaurant] - drop_time[o.drop_hub] - queue_effect * o.queue \
            - item_effect * o.items - cash_effect * o.cash - partner_effect[o.partner]
        distance_in_time = o.road_km * time_factor

        for vehicle in range(4):
            is_vehicle = o.vehicle == vehicle
            extra = rider_pace[o.rider[is_vehicle]] + rider_rating_pace[o.rider_rating[is_vehicle]] + rider_week_pace[o.rider_week[is_vehicle]]
            d = distance_in_time[is_vehicle]
            vehicle_pace[vehicle] = np.clip(np.sum(d * (left[is_vehicle] - d * extra)) / (np.sum(d ** 2) + 1.0), 1.5, 15.0)

        left_after_vehicle = left - distance_in_time * vehicle_pace[o.vehicle]
        rider_pace = pace_per_group(o.rider, n_rider, distance_in_time, left_after_vehicle, 100.0)

        left_after_rider = left_after_vehicle - distance_in_time * rider_pace[o.rider]
        rider_rating_pace = pace_per_group(o.rider_rating, n_rider_rating, distance_in_time, left_after_rider, 150.0)

        left_after_rating = left_after_rider - distance_in_time * rider_rating_pace[o.rider_rating]
        rider_week_pace = pace_per_group(o.rider_week, n_rider_week, distance_in_time, left_after_rating, week_penalty)

        # 6. Time-of-day factor (24 numbers), then centre it at 1 and move the scale into the paces.
        pace_now = np.maximum(o.road_km * (vehicle_pace[o.vehicle] + rider_pace[o.rider] + rider_rating_pace[o.rider_rating] + rider_week_pace[o.rider_week]), 0.1)
        top = np.bincount(o.hour, weights=pace_now * day_factor[o.day] * left, minlength=24) + 30.0
        bottom = np.bincount(o.hour, weights=(pace_now * day_factor[o.day]) ** 2, minlength=24) + 30.0
        hour_factor = np.clip(top / bottom, 0.6, 1.8)
        centre = hour_factor.mean()
        hour_factor /= centre
        vehicle_pace *= centre
        rider_pace *= centre
        rider_rating_pace *= centre
        rider_week_pace *= centre

        # 7. Day factor (120 numbers; storm days come out above 1).
        top = np.bincount(o.day, weights=pace_now * hour_factor[o.hour] * left, minlength=N_DAYS) + 30.0
        bottom = np.bincount(o.day, weights=(pace_now * hour_factor[o.hour]) ** 2, minlength=N_DAYS) + 30.0
        day_factor = np.clip(top / bottom, 0.6, 2.2)

    return dict(rest_b=restaurant_time, drop_b=drop_time, vp=vehicle_pace, rs_p=rider_pace, rsr_p=rider_rating_pace,
                rsrw_p=rider_week_pace, hm=hour_factor, dm=day_factor, qc=queue_effect, ic=item_effect,
                cc=cash_effect, pb=partner_effect)


def predict_physics_model(df, fitted, rows):
    """Use a fitted physics model on `rows`. Returns the prediction and the parts we also want as features."""
    o = Orders(df, rows)
    time_factor = fitted['hm'][o.hour] * fitted['dm'][o.day]
    pace = (fitted['vp'][o.vehicle] + fitted['rs_p'][o.rider]
            + fitted['rsr_p'][o.rider_rating] + fitted['rsrw_p'][o.rider_week])
    prediction = (
        fitted['rest_b'][o.restaurant] + fitted['drop_b'][o.drop_hub] + fitted['qc'] * o.queue
        + fitted['ic'] * o.items + fitted['cc'] * o.cash + fitted['pb'][o.partner]
        + o.road_km * pace * time_factor
    )
    parts = [fitted['rest_b'][o.restaurant], fitted['drop_b'][o.drop_hub], pace, time_factor, fitted['rsrw_p'][o.rider_week]]
    return prediction, parts


def run_physics_model_in_folds(df, minutes, n_train, sizes, folds):
    """5-fold ALS. Every train row is predicted by a model that never saw it.

    Test rows get the average of the 5 models.
    Returns (oof prediction, test prediction, oof parts table, test parts table).
    """
    test_rows = np.arange(n_train, len(df))
    oof_prediction = np.zeros(n_train)
    test_prediction = np.zeros(len(test_rows))
    oof_parts = np.zeros((n_train, 5))
    test_parts = np.zeros((len(test_rows), 5))

    for learn_rows, check_rows in folds:
        fitted = fit_physics_model(df, learn_rows, minutes[learn_rows], sizes)

        prediction, parts = predict_physics_model(df, fitted, check_rows)
        oof_prediction[check_rows] = prediction
        oof_parts[check_rows] = np.column_stack(parts)

        prediction, parts = predict_physics_model(df, fitted, test_rows)
        test_prediction += prediction / 5.0
        test_parts += np.column_stack(parts) / 5.0

    return oof_prediction, test_prediction, oof_parts, test_parts


# ===========================================================================
# PART C. Features for the trees
# ===========================================================================
FEATURE_COLUMNS = [
    'partner', 'veh', 'pay', 'is_cod', 'cuis', 'hour', 'minute', 'hour_f', 'dow', 'is_weekend',
    'day_idx', 'week_idx', 'week_mod_9', 'sin_w9', 'cos_w9', 'dh_cnt', 'city_pm_30m', 'city_pm_60m',
    'items_count', 'order_value', 'restaurant_rating', 'rider_age', 'rider_rating',
    'rest_cnt', 'drop_cnt', 'dist_km', 'road_dist_km', 'detour_km', 'cross_river',
    'bridge_gap_km', 'bridge_id', 'bridge_dir', 's_rest_river', 's_drop_river', 'min_s_river', 'angle_rad',
    'd_rest_to_b1', 'd_drop_to_b1', 'd_rest_to_b2', 'd_drop_to_b2', 'd_rest_to_b3', 'd_drop_to_b3',
    'rest_cx', 'rest_cy', 'drop_cx', 'drop_cy',
    'rest_exp_15m', 'rest_exp_30m', 'rest_exp_it_15m', 'rest_prev_15m', 'rest_prev_30m',
    'rest_next_15m', 'rest_dt_prev', 'rest_dt_next',
    'rider_sig_id', 'rider_sig_rat_id', 'rsr_w9_id', 'rsr_w9_cnt',
]
PHYSICS_PART_NAMES = ['als_rest_b', 'als_drop_b', 'als_pace', 'als_tm', 'als_rsrw']


def make_feature_matrices(df, n_train, oof_prediction, test_prediction, oof_parts, test_parts):
    """The table for the trees: the columns above + the physics model's outputs (as 32-bit numbers)."""
    train_table = df.iloc[:n_train][FEATURE_COLUMNS].copy()
    test_table = df.iloc[n_train:][FEATURE_COLUMNS].copy()

    for i, name in enumerate(PHYSICS_PART_NAMES):
        train_table[name] = oof_parts[:, i]
        test_table[name] = test_parts[:, i]
    train_table['als_pred'] = oof_prediction
    test_table['als_pred'] = test_prediction
    train_table['als_trav'] = train_table['road_dist_km'] * train_table['als_pace'] * train_table['als_tm']
    test_table['als_trav'] = test_table['road_dist_km'] * test_table['als_pace'] * test_table['als_tm']

    return train_table.values.astype(np.float32), test_table.values.astype(np.float32)


# ===========================================================================
# PART D. Trees that learn the physics model's mistakes
# ===========================================================================
def train_lightgbm(settings, seed, features_learn, target_learn, features_check, target_check):
    model = lgb.LGBMRegressor(
        n_estimators=2500, subsample=0.8, subsample_freq=1, random_state=seed, n_jobs=8, verbose=-1, **settings)
    model.fit(features_learn, target_learn, eval_set=[(features_check, target_check)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def train_catboost(learning_rate, seed, features_learn, target_learn, features_check, target_check):
    model = CatBoostRegressor(iterations=3000, learning_rate=learning_rate, depth=6, l2_leaf_reg=5.0,
                              random_seed=seed, thread_count=8, verbose=0)
    model.fit(features_learn, target_learn, eval_set=(features_check, target_check),
              early_stopping_rounds=200, verbose=False)
    return model


def main():
    started = time.time()

    print('1. Building the table (clusters, queue, rider ids, river)...')
    df, minutes, n_train, n_restaurants, n_hubs = build_table()
    sizes = (n_restaurants, n_hubs, df['rider_sig_id'].max() + 1, df['rider_sig_rat_id'].max() + 1, df['rsr_w9_id'].max() + 1)
    print(f'   done in {time.time() - started:.1f}s | restaurants={n_restaurants}, drop hubs={n_hubs}, rider-rating groups={sizes[3]}')

    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(n_train)))

    print('2. Physics model (ALS) in 5 folds...')
    oof_als, pred_als, oof_parts, test_parts = run_physics_model_in_folds(df, minutes, n_train, sizes, folds)
    print(f'   physics model out-of-fold RMSE = {rmse(minutes, oof_als):.5f}')

    X_train, X_test = make_feature_matrices(df, n_train, oof_als, pred_als, oof_parts, test_parts)
    mistake = minutes - oof_als                                  # what the trees must learn
    np.savez('work/v49_features.npz', X_tr=X_train, X_te=X_test, oof_als=oof_als, pred_als=pred_als)   # used by stages 4 and 5

    n_test = len(pred_als)
    oof = {name: np.zeros(n_train) for name in ('lgb63', 'lgb95', 'cb6', 'cb6_log')}
    pred = {name: np.zeros(n_test) for name in oof}
    log_minutes = np.log1p(minutes)

    print('3. LightGBM (63 and 95 leaves) and CatBoost (plain and log target) in 5 folds...')
    for fold, (learn, check) in enumerate(folds):
        args = (X_train[learn], mistake[learn], X_train[check], mistake[check])

        model = train_lightgbm(dict(learning_rate=0.025, num_leaves=63, min_child_samples=40, colsample_bytree=0.75,
                                    reg_alpha=1.0, reg_lambda=5.0), 42 + fold, *args)
        oof['lgb63'][check] = oof_als[check] + model.predict(X_train[check])
        pred['lgb63'] += (pred_als + model.predict(X_test)) / 5.0

        model = train_lightgbm(dict(learning_rate=0.02, num_leaves=95, min_child_samples=50, colsample_bytree=0.7,
                                    reg_alpha=2.0, reg_lambda=8.0), 142 + fold, *args)
        oof['lgb95'][check] = oof_als[check] + model.predict(X_train[check])
        pred['lgb95'] += (pred_als + model.predict(X_test)) / 5.0

        model = train_catboost(0.055, 42 + fold, *args)
        oof['cb6'][check] = oof_als[check] + model.predict(X_train[check])
        pred['cb6'] += (pred_als + model.predict(X_test)) / 5.0

        # This one predicts log(1 + minutes) directly (no physics residual), then converts back.
        model = train_catboost(0.05, 242 + fold, X_train[learn], log_minutes[learn], X_train[check], log_minutes[check])
        oof['cb6_log'][check] = np.expm1(model.predict(X_train[check]))
        pred['cb6_log'] += np.expm1(model.predict(X_test)) / 5.0

        print(f'   fold {fold} done | CB6={rmse(minutes[check], oof["cb6"][check]):.4f} '
              f'| CB6_log={rmse(minutes[check], oof["cb6_log"][check]):.4f} ({time.time() - started:.0f}s)')

    for name in oof:
        print(f'   {name:8s} out-of-fold RMSE = {rmse(minutes, oof[name]):.5f}')

    np.savez(
        'work/v49_models.npz', oof_als=oof_als, pred_als=pred_als,
        oof_lgb63=oof['lgb63'], pred_lgb63=pred['lgb63'], oof_lgb95=oof['lgb95'], pred_lgb95=pred['lgb95'],
        oof_cb6=oof['cb6'], pred_cb6=pred['cb6'], oof_cb6_log=oof['cb6_log'], pred_cb6_log=pred['cb6_log'])


if __name__ == '__main__':
    main()

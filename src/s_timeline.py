"""Stage: "rider timeline" features. (The idea comes from Gemini's v81 script; we rewrote it in plain style.)

The idea in plain words
-----------------------
A rider can only do one delivery at a time. So if we line up all the orders of ONE rider in time order,
the orders around an order tell us something about how long that order took:

  * if the next order of this rider starts only 20 minutes later, this delivery cannot have taken 40 minutes;
  * if the rider had to ride far from the previous drop to reach this restaurant, the pickup is late (deadhead);
  * long gaps mean a new shift started, so the rider is fresh.

Nothing here uses the answer (delivery_minutes). Only the inputs of train AND test orders are used,
which the competition rules allow.

How we find "the same rider"
----------------------------
There are no rider ids, so we use a fingerprint: partner + vehicle + age + rating (rounded to 2 decimals).
About 300 fingerprints exist. Some fingerprints are shared by several riders; that adds noise but it still helps.

Output
------
work/v81_timeline_features.npz  with X_tl_tr, X_tl_te (83 columns) and the column names.

Run (from the repo root):  python src/s_timeline.py
"""
import time

import numpy as np
import pandas as pd

DATA_FOLDER = 'data'
RIVER_FILE = 'artifacts/river_model_v4.npz'
OUTPUT_FILE = 'work/v81_timeline_features.npz'

# City centre, used to turn degrees into kilometres.
CITY_LAT, CITY_LON = 16.52, 75.04
KM_PER_DEGREE_Y = 111.0
KM_PER_DEGREE_X = 111.0 * np.cos(np.radians(CITY_LAT))

BIG_GAP = 9999.0                 # "no such neighbour" for time gaps
NEW_SHIFT_AFTER_MINUTES = 360.0  # a gap longer than 6 hours starts a new shift


# ===========================================================================
# Step 1. Read the orders and prepare simple columns
# ===========================================================================
def read_orders():
    """Train and test stacked together (no target). Returns the table and the number of train rows."""
    train = pd.read_csv(f'{DATA_FOLDER}/train.csv')
    test = pd.read_csv(f'{DATA_FOLDER}/test.csv')
    df = pd.concat([train.drop(columns=['delivery_minutes']), test], ignore_index=True)
    return df, len(train)


def find_partner_and_time(df):
    """Partner (0 = A, 1 = B, 2 = C) and the local time of every order."""
    text = df['order_time'].astype(str)

    is_a = text.str.match(r'^\d{2}-\d{2}-\d{4} \d{2}:\d{2}$').values
    is_c = text.str.match(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$').values
    is_b = ~(is_a | is_c)

    partner = np.ones(len(df), dtype=np.int8)
    partner[is_a] = 0
    partner[is_c] = 2

    time = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
    time.iloc[is_a] = pd.to_datetime(text.iloc[is_a], format='%d-%m-%Y %H:%M')
    time.iloc[is_b] = pd.to_datetime(text.iloc[is_b], format='%Y-%m-%d %H:%M:%S')
    time.iloc[is_c] = pd.to_datetime(text.iloc[is_c], format='%Y-%m-%dT%H:%M:%SZ') + pd.Timedelta(hours=5, minutes=30)
    return partner, time


def vehicle_deadhead_pace(df):
    """Rough minutes per km of an EMPTY rider (riding to the restaurant), by vehicle type.

    Gemini's rule, kept unchanged so that the scores stay the same:
      names containing 'cycle' -> 6.5, names containing 'scoot' or 'ev' -> 4.2, everything else -> 3.5.
    Note: 'motorcycle' also contains 'cycle', so motorcycles get the bicycle value 6.5.
    """
    names = df['rider_vehicle'].astype(str).str.lower().values
    pace = np.full(len(df), 4.0, dtype=np.float32)

    for i, name in enumerate(names):
        if 'cycle' in name:
            pace[i] = 6.5
        elif 'scoot' in name or 'ev' in name:
            pace[i] = 4.2
        else:
            pace[i] = 3.5
    return pace


class RiverRoads:
    """Distances that respect the river: a trip across the river must go through one of the bridges."""

    def __init__(self, river_file):
        river = np.load(river_file)
        self.bridge_x = (river['bridge_lons'] - CITY_LON) * KM_PER_DEGREE_X
        self.bridge_y = (river['bridge_lats'] - CITY_LAT) * KM_PER_DEGREE_Y
        self.river_lat = river['rlat_knots']
        self.river_lon = river['knot_lons']

    def side_of_river(self, lat, lon):
        """1 = east of the river, 0 = west."""
        return (lon - np.interp(lat, self.river_lat, self.river_lon) > 0).astype(np.int8)

    def routed_distance(self, x1, y1, side1, x2, y2, side2):
        """Returns (straight km, crosses river?, road km) between two lists of points."""
        straight = np.hypot(x2 - x1, y2 - y1)
        crosses = side1 != side2
        through_each_bridge = (
            np.hypot(x1[:, None] - self.bridge_x[None, :], y1[:, None] - self.bridge_y[None, :])
            + np.hypot(x2[:, None] - self.bridge_x[None, :], y2[:, None] - self.bridge_y[None, :])
        )
        via_best_bridge = through_each_bridge.min(axis=1)
        road = np.where(crosses, via_best_bridge, straight).astype(np.float32)
        return straight, crosses.astype(np.float32), road


# ===========================================================================
# Step 2. The output columns
# ===========================================================================
def allocate_columns(n_orders):
    """One empty array per feature, created in the order the columns will be saved."""
    columns = {}

    def new(name, fill=np.nan):
        columns[name] = np.full(n_orders, fill, dtype=np.float32)

    new('tl_cnt_g', 0.0)                                  # how many orders this fingerprint has
    for k in [1, 2, 3, 4, 5]:
        new(f'tl_gp{k}', BIG_GAP)                         # minutes since the k-th previous order
        new(f'tl_gn{k}', BIG_GAP)                         # minutes until the k-th next order
    for k in [1, 2, 3, 4]:
        new(f'tl_ddr_p{k}')                               # km from the k-th previous DROP to this restaurant
        new(f'tl_ddr_p{k}_cr', 0.0)                       # ... does that ride cross the river?
        new(f'tl_ddr_p{k}_rd')                            # ... road km (through a bridge if needed)
        new(f'tl_rd_prev{k}')                             # road km of the k-th previous trip itself
        new(f'tl_cr_prev{k}', 0.0)
    for k in [1, 2, 3]:
        new(f'tl_ddr_n{k}')                               # km from THIS drop to the k-th next restaurant
        new(f'tl_ddr_n{k}_cr', 0.0)
        new(f'tl_ddr_n{k}_rd')
        new(f'tl_rd_next{k}')
        new(f'tl_cr_next{k}', 0.0)
    for k in [1, 2]:
        new(f'tl_drr_p{k}')                               # km between this restaurant and the previous / next one
        new(f'tl_drr_n{k}')

    new('tl_gp_near3', BIG_GAP)
    new('tl_gp_near6', BIG_GAP)
    new('tl_gn_near3', BIG_GAP)
    new('tl_gn_near6', BIG_GAP)
    for window in [30, 60, 120, 240]:
        new(f'tl_cnt_m{window}', 0.0)                     # orders of this fingerprint in the previous `window` minutes
    for window in [30, 60, 120, 240]:
        new(f'tl_cnt_p{window}', 0.0)                     # ... and in the next `window` minutes
    new('tl_cnt_day', 0.0)
    new('tl_rank_day', 0.0)
    new('tl_orders_since_6h', 0.0)
    new('tl_orders_until_6h', 0.0)
    new('tl_shift_len', 0.0)
    new('tl_shift_pos', 0.5)
    new('tl_time_since_shift_start', 0.0)
    new('tl_time_until_shift_end', 0.0)
    new('tl_prev_same_rest', 0.0)
    new('tl_next_same_rest', 0.0)
    new('tl_prev_hour_diff')
    new('tl_next_hour_diff')
    new('tl_min_ddr_p5_180')
    new('tl_min_ddr_n5_180')
    new('tl_gp_of_min_ddr_p5')
    new('tl_gn_of_min_ddr_n5')
    new('tl_ddr_p1_eta')
    new('tl_ddr_n1_eta')
    new('tl_gp1_minus_prev_eta')
    new('tl_gn1_minus_curr_eta')
    new('tl_gp_ratio', 0.5)
    return columns


class OneRider:
    """The orders of one fingerprint, sorted by time. Short names keep the formulas readable."""

    def __init__(self, rows, orders):
        order_in_time = rows[np.argsort(orders['minute'][rows])]
        self.rows = order_in_time                       # row numbers in the big table, in time order
        self.count = len(order_in_time)
        self.minute = orders['minute'][order_in_time]
        self.day = orders['day'][order_in_time]
        self.hour = orders['hour'][order_in_time]
        self.rest_x = orders['rest_x'][order_in_time]
        self.rest_y = orders['rest_y'][order_in_time]
        self.drop_x = orders['drop_x'][order_in_time]
        self.drop_y = orders['drop_y'][order_in_time]
        self.rest_side = orders['rest_side'][order_in_time]
        self.drop_side = orders['drop_side'][order_in_time]
        self.trip_road_km = orders['trip_road_km'][order_in_time]
        self.trip_crosses = orders['trip_crosses'][order_in_time]


# ===========================================================================
# Step 3. Fill the columns, one family at a time, for one rider
# ===========================================================================
def add_time_gaps(cols, r):
    """Minutes between this order and the 1st to 5th previous / next order of the same rider."""
    for lag in range(1, 6):
        if r.count > lag:
            gap = r.minute[lag:] - r.minute[:-lag]
            cols[f'tl_gp{lag}'][r.rows[lag:]] = gap
            cols[f'tl_gn{lag}'][r.rows[:-lag]] = gap


def add_deadhead_distances(cols, roads, r):
    """How far the rider had to ride from the previous drop to this restaurant (and to the next one)."""
    for lag in range(1, 5):
        if r.count > lag:
            straight, crosses, road = roads.routed_distance(
                r.drop_x[:-lag], r.drop_y[:-lag], r.drop_side[:-lag], r.rest_x[lag:], r.rest_y[lag:], r.rest_side[lag:])
            cols[f'tl_ddr_p{lag}'][r.rows[lag:]] = straight
            cols[f'tl_ddr_p{lag}_cr'][r.rows[lag:]] = crosses
            cols[f'tl_ddr_p{lag}_rd'][r.rows[lag:]] = road
            cols[f'tl_rd_prev{lag}'][r.rows[lag:]] = r.trip_road_km[:-lag]
            cols[f'tl_cr_prev{lag}'][r.rows[lag:]] = r.trip_crosses[:-lag]

    for lag in range(1, 4):
        if r.count > lag:
            straight, crosses, road = roads.routed_distance(
                r.drop_x[:-lag], r.drop_y[:-lag], r.drop_side[:-lag], r.rest_x[lag:], r.rest_y[lag:], r.rest_side[lag:])
            cols[f'tl_ddr_n{lag}'][r.rows[:-lag]] = straight
            cols[f'tl_ddr_n{lag}_cr'][r.rows[:-lag]] = crosses
            cols[f'tl_ddr_n{lag}_rd'][r.rows[:-lag]] = road
            cols[f'tl_rd_next{lag}'][r.rows[:-lag]] = r.trip_road_km[lag:]
            cols[f'tl_cr_next{lag}'][r.rows[:-lag]] = r.trip_crosses[lag:]


def add_restaurant_distances(cols, r):
    """Distance between this restaurant and the previous / next restaurant of the same rider."""
    for lag in range(1, 3):
        if r.count > lag:
            between = np.hypot(r.rest_x[lag:] - r.rest_x[:-lag], r.rest_y[lag:] - r.rest_y[:-lag])
            cols[f'tl_drr_p{lag}'][r.rows[lag:]] = between
            cols[f'tl_drr_n{lag}'][r.rows[:-lag]] = between

    if r.count > 1:
        close_in_x = np.abs(r.rest_x[1:] - r.rest_x[:-1]) < 0.05           # under 50 m apart = same restaurant
        close_in_y = np.abs(r.rest_y[1:] - r.rest_y[:-1]) < 0.05
        same_restaurant = (close_in_x & close_in_y).astype(np.float32)
        cols['tl_prev_same_rest'][r.rows[1:]] = same_restaurant
        cols['tl_next_same_rest'][r.rows[:-1]] = same_restaurant

        hour_change = (r.hour[1:] - r.hour[:-1]).astype(np.float32)
        cols['tl_prev_hour_diff'][r.rows[1:]] = hour_change
        cols['tl_next_hour_diff'][r.rows[:-1]] = hour_change


def add_window_counts(cols, r):
    """How many orders this rider had in the previous / next 30, 60, 120, 240 minutes."""
    position = np.arange(r.count)
    for window in [30, 60, 120, 240]:
        first_inside = np.searchsorted(r.minute, r.minute - window)
        after_last_inside = np.searchsorted(r.minute, r.minute + window, side='right')
        cols[f'tl_cnt_m{window}'][r.rows] = position - first_inside
        cols[f'tl_cnt_p{window}'][r.rows] = after_last_inside - position - 1


def add_day_counts(cols, r):
    """Orders of this rider on the same day, and the position of this order in that day."""
    cols['tl_cnt_g'][r.rows] = r.count

    _, which_day, orders_per_day = np.unique(r.day, return_inverse=True, return_counts=True)
    cols['tl_cnt_day'][r.rows] = orders_per_day[which_day]

    day_start = 0
    for i in range(1, r.count + 1):
        day_ended = (i == r.count) or (r.day[i] != r.day[day_start])
        if day_ended:
            cols['tl_rank_day'][r.rows[day_start:i]] = np.arange(i - day_start, dtype=np.float32)
            day_start = i


def add_shifts(cols, r):
    """Cut the rider's orders into shifts (a gap over 6 hours starts a new shift) and describe the position."""
    shift_start = 0
    for i in range(1, r.count + 1):
        shift_ended = (i == r.count) or (r.minute[i] - r.minute[i - 1] > NEW_SHIFT_AFTER_MINUTES)
        if not shift_ended:
            continue

        rows = r.rows[shift_start:i]
        length = i - shift_start
        cols['tl_orders_since_6h'][rows] = np.arange(length, dtype=np.float32)
        cols['tl_orders_until_6h'][rows] = np.arange(length - 1, -1, -1, dtype=np.float32)
        cols['tl_shift_len'][rows] = length
        cols['tl_shift_pos'][rows] = np.arange(length, dtype=np.float32) / max(length - 1, 1)
        cols['tl_time_since_shift_start'][rows] = r.minute[shift_start:i] - r.minute[shift_start]
        cols['tl_time_until_shift_end'][rows] = r.minute[i - 1] - r.minute[shift_start:i]
        shift_start = i


def add_nearest_neighbours(cols, r):
    """For each order, look at the few previous / next orders of the rider and find the closest one in space.

    "Closest" = the previous drop that is nearest to this restaurant (or the next restaurant nearest to this drop).
    We also record the first previous order within 3 km and within 6 km.
    """
    for i in range(r.count):
        this_row = r.rows[i]

        # --- looking back
        best_distance, gap_of_best = 99.0, np.nan
        found_within_3, found_within_6 = False, False
        for j in range(i - 1, max(-1, i - 12), -1):
            gap = r.minute[i] - r.minute[j]
            if gap > 240.0:
                break
            distance = np.hypot(r.rest_x[i] - r.drop_x[j], r.rest_y[i] - r.drop_y[j])
            if not found_within_3 and distance < 3.0:
                cols['tl_gp_near3'][this_row] = gap
                found_within_3 = True
            if not found_within_6 and distance < 6.0:
                cols['tl_gp_near6'][this_row] = gap
                found_within_6 = True
            if gap <= 180.0 and i - j <= 5 and distance < best_distance:
                best_distance, gap_of_best = distance, gap
        if best_distance < 99.0:
            cols['tl_min_ddr_p5_180'][this_row] = best_distance
            cols['tl_gp_of_min_ddr_p5'][this_row] = gap_of_best

        # --- looking forward
        best_distance, gap_of_best = 99.0, np.nan
        found_within_3, found_within_6 = False, False
        for j in range(i + 1, min(r.count, i + 12)):
            gap = r.minute[j] - r.minute[i]
            if gap > 240.0:
                break
            distance = np.hypot(r.rest_x[j] - r.drop_x[i], r.rest_y[j] - r.drop_y[i])
            if not found_within_3 and distance < 3.0:
                cols['tl_gn_near3'][this_row] = gap
                found_within_3 = True
            if not found_within_6 and distance < 6.0:
                cols['tl_gn_near6'][this_row] = gap
                found_within_6 = True
            if gap <= 180.0 and j - i <= 5 and distance < best_distance:
                best_distance, gap_of_best = distance, gap
        if best_distance < 99.0:
            cols['tl_min_ddr_n5_180'][this_row] = best_distance
            cols['tl_gn_of_min_ddr_n5'][this_row] = gap_of_best


def add_slack_columns(cols, pace, trip_road_km):
    """Combine columns: could the rider physically make it? (gap minus the expected travel time)."""
    gap_prev = np.clip(cols['tl_gp1'], 0, 1000)
    gap_next = np.clip(cols['tl_gn1'], 0, 1000)

    cols['tl_ddr_p1_eta'] = cols['tl_ddr_p1_rd'] * pace                     # minutes to ride from the previous drop
    cols['tl_ddr_n1_eta'] = cols['tl_ddr_n1_rd'] * pace
    cols['tl_gp1_minus_prev_eta'] = gap_prev - (cols['tl_rd_prev1'] * pace + 18.0)    # 18 min = a typical prep + drop time
    cols['tl_gn1_minus_curr_eta'] = gap_next - (trip_road_km * pace + 18.0)
    cols['tl_gp_ratio'] = gap_prev / (gap_prev + gap_next + 1.0)


# ===========================================================================
# Main
# ===========================================================================
def build_timeline_features():
    """Returns (list of column names, matrix with one row per order of train+test, n_train)."""
    df, n_train = read_orders()
    n_orders = len(df)

    partner, time = find_partner_and_time(df)
    roads = RiverRoads(RIVER_FILE)

    # Simple columns for every order.
    orders = {
        'minute': (time - time.min()).dt.total_seconds().values / 60.0,
        'day': (time.dt.normalize() - time.dt.normalize().min()).dt.days.values,
        'hour': time.dt.hour.values,
        'rest_x': (df['restaurant_lon'].values - CITY_LON) * KM_PER_DEGREE_X,
        'rest_y': (df['restaurant_lat'].values - CITY_LAT) * KM_PER_DEGREE_Y,
        'drop_x': (df['drop_lon'].values - CITY_LON) * KM_PER_DEGREE_X,
        'drop_y': (df['drop_lat'].values - CITY_LAT) * KM_PER_DEGREE_Y,
        'rest_side': roads.side_of_river(df['restaurant_lat'].values, df['restaurant_lon'].values),
        'drop_side': roads.side_of_river(df['drop_lat'].values, df['drop_lon'].values),
    }
    _, trip_crosses, trip_road_km = roads.routed_distance(
        orders['rest_x'], orders['rest_y'], orders['rest_side'], orders['drop_x'], orders['drop_y'], orders['drop_side'])
    orders['trip_crosses'] = trip_crosses
    orders['trip_road_km'] = trip_road_km

    # The rider fingerprint.
    fingerprint = (
        pd.Series(partner).astype(str) + '_' + df['rider_vehicle'].astype(str) + '_'
        + df['rider_age'].fillna(-1).astype(int).astype(str) + '_'
        + df['rider_rating'].fillna(-1).round(2).astype(str)
    ).values
    rows_of_fingerprint = {}
    for row, key in enumerate(fingerprint):
        rows_of_fingerprint.setdefault(key, []).append(row)

    cols = allocate_columns(n_orders)
    print(f'{len(rows_of_fingerprint)} rider fingerprints across {n_orders:,} orders (train + test)')

    for rows in rows_of_fingerprint.values():
        rider = OneRider(np.array(rows, dtype=np.int32), orders)
        add_day_counts(cols, rider)
        add_time_gaps(cols, rider)
        add_deadhead_distances(cols, roads, rider)
        add_restaurant_distances(cols, rider)
        add_window_counts(cols, rider)
        add_shifts(cols, rider)
        add_nearest_neighbours(cols, rider)

    add_slack_columns(cols, vehicle_deadhead_pace(df), trip_road_km)

    names = list(cols.keys())
    matrix = np.column_stack([cols[name] for name in names]).astype(np.float32)
    return names, matrix, n_train


def main():
    started = time.time()
    names, matrix, n_train = build_timeline_features()
    np.savez_compressed(OUTPUT_FILE, X_tl_tr=matrix[:n_train], X_tl_te=matrix[n_train:], names=np.array(names))
    print(f'Saved {OUTPUT_FILE}: {matrix.shape[1]} features in {time.time() - started:.1f}s')


if __name__ == '__main__':
    main()

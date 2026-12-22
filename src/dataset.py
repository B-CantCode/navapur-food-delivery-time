"""Loading the raw files and building the basic (first-look) features.

Everything here is plain pandas. No model is trained in this file.
"""
import os

import numpy as np
import pandas as pd

DATA_FOLDER = os.environ.get('NAVAPUR_DATA', 'data').rstrip('/') + '/'

# Partner codes. The partner is hidden in the format of the order_time text.
PARTNER_A, PARTNER_B, PARTNER_C = 0, 1, 2

# Day 0 of the data (the first order is on this date).
START_DATE = pd.Timestamp('2026-10-01')

# Different spellings of the same thing -> one clean name.
VEHICLE_SYNONYMS = {
    'bike': 'motorcycle',
    'scooty': 'scooter',
    'ev': 'e-scooter',
    'electric_scooter': 'e-scooter',
    'cycle': 'bicycle',
}
PAYMENT_SYNONYMS = {'cash_on_delivery': 'cod', 'cash': 'cod'}


def find_partner(order_time):
    """Look at the text of order_time and decide which partner sent the order.

    A: 28-01-2027 10:55              (day first, no seconds)
    B: 2027-01-21 08:17:26           (year first)
    C: 2026-12-25T06:20:40Z          (ends with Z = UTC time)
    """
    partner = np.full(len(order_time), PARTNER_A)
    partner[order_time.str[4] == '-'] = PARTNER_B   # year comes first
    partner[order_time.str.endswith('Z')] = PARTNER_C
    return partner


def read_local_time(order_time, partner):
    """Turn the text into real dates. Partner C is UTC, so we add 5h30 to get local time."""
    time = pd.Series(pd.NaT, index=order_time.index, dtype='datetime64[ns]')

    is_a = partner == PARTNER_A
    time[is_a] = pd.to_datetime(order_time[is_a], format='%d-%m-%Y %H:%M')

    is_b = partner == PARTNER_B
    time[is_b] = pd.to_datetime(order_time[is_b], format='%Y-%m-%d %H:%M:%S')

    is_c = partner == PARTNER_C
    time[is_c] = pd.to_datetime(order_time[is_c], format='%Y-%m-%dT%H:%M:%SZ') + pd.Timedelta(hours=5, minutes=30)

    return time


def load_data():
    """Read train and test, stack them in one table and add `partner` and `time`.

    Column `is_train` is 1 for train rows and 0 for test rows.
    The test rows get an empty (NaN) delivery_minutes.
    """
    train = pd.read_csv(DATA_FOLDER + 'train.csv')
    test = pd.read_csv(DATA_FOLDER + 'test.csv')
    test['delivery_minutes'] = np.nan
    train['is_train'] = 1
    test['is_train'] = 0

    df = pd.concat([train, test], ignore_index=True)
    df['partner'] = find_partner(df.order_time)
    df['time'] = read_local_time(df.order_time, df.partner)
    return df


def clean_vehicle(df):
    """Lower-case the vehicle name and merge synonyms. Returns text like 'motorcycle'."""
    return df.rider_vehicle.str.lower().replace(VEHICLE_SYNONYMS)


def clean_payment(df):
    """Lower-case the payment name and merge synonyms. Returns text like 'upi', 'cod'."""
    return df.payment_method.str.lower().replace(PAYMENT_SYNONYMS)


def number_the_names(names):
    """Give every different name a number (in alphabetical order): 'a'->0, 'b'->1, ..."""
    numbers = {name: i for i, name in enumerate(sorted(names.unique()))}
    return names.map(numbers)


def straight_line_km(lat1, lon1, lat2, lon2):
    """Distance over the Earth between two points, in km (haversine formula)."""
    earth_radius = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    half_dlat = np.sin((lat2 - lat1) / 2)
    half_dlon = np.sin((lon2 - lon1) / 2)
    a = half_dlat ** 2 + np.cos(lat1) * np.cos(lat2) * half_dlon ** 2
    return 2 * earth_radius * np.arcsin(np.sqrt(a))


def basic_features(df):
    """The first table of numbers the models can use (one row per order)."""
    X = pd.DataFrame(index=df.index)
    time = df.time

    # --- who and when
    X['p'] = df.partner
    X['hour'] = time.dt.hour + time.dt.minute / 60
    X['dow'] = time.dt.dayofweek                                         # 0 = Monday
    X['day'] = (time - START_DATE).dt.total_seconds() / 86400            # days since the start
    X['dom'] = time.dt.day                                               # day of the month
    X['has_sec'] = (df.partner > 0).astype(int)                          # partner A has no seconds

    # --- how far
    X['km'] = straight_line_km(df.restaurant_lat, df.restaurant_lon, df.drop_lat, df.drop_lon)
    X['dy'] = (df.drop_lat - df.restaurant_lat) * 111                    # 1 degree of latitude = 111 km
    X['dx'] = (df.drop_lon - df.restaurant_lon) * 111 * np.cos(np.radians(16.5))
    X['manh'] = X.dy.abs() + X.dx.abs()                                  # "city block" distance

    # --- copied as they are
    for column in ['restaurant_lat', 'restaurant_lon', 'drop_lat', 'drop_lon', 'restaurant_rating',
                   'items_count', 'order_value', 'rider_age', 'rider_rating']:
        X[column] = df[column]
    X['age_na'] = df.rider_age.isna().astype(int)                        # 1 when the age is missing

    # --- categories turned into numbers
    X['cuisine'] = number_the_names(df.cuisine)
    X['pay'] = number_the_names(clean_payment(df))
    X['veh'] = number_the_names(clean_vehicle(df))

    X['val_per_item'] = df.order_value / df.items_count
    return X

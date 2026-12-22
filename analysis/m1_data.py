"""Module 1: look at the data. Run from the repo root:  python analysis/m1_data.py
(needs data/train.csv and data/test.csv)"""
import pandas as pd, numpy as np

# --- Step 1: load the two files -------------------------------------------------
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
print('train rows, columns:', train.shape)          # 77,382 orders with the answer
print('test  rows, columns:', test.shape)           # 33,061 orders without it
print('columns only in train:', set(train.columns) - set(test.columns))   # the target
print()
print(train.head(3).T)                               # first 3 orders, one column per line

# --- Step 2: the target ---------------------------------------------------------
y = train['delivery_minutes']
print('\ndelivery_minutes: mean %.1f  median %.1f  min %.1f  max %.1f' % (y.mean(), y.median(), y.min(), y.max()))

# --- Step 3: the three partners hide in the time format -----------------------
t = train['order_time'].astype(str)
partner = np.where(t.str.endswith('Z'), 'C',                                   # 2026-12-25T06:20:40Z
          np.where(t.str.match(r'^\d{2}-\d{2}-\d{4} \d{2}:\d{2}$'), 'A', 'B'))   # 28-01-2027 10:55  vs  2027-01-21 08:17:26
train['partner'] = partner
print('\nexamples of each time format:')
for p in 'ABC':
    print(' ', p, '->', t[train.partner == p].iloc[0])
print('\nrows and mean delivery time by partner:')
print(train.groupby('partner')['delivery_minutes'].agg(['count', 'mean']).round(2))

# --- Step 4: partner C is in UTC, so put it on local time (+5:30) -------------
tt = pd.Series(pd.NaT, index=train.index, dtype='datetime64[ns]')
tt[train.partner == 'A'] = pd.to_datetime(t[train.partner == 'A'], format='%d-%m-%Y %H:%M')
tt[train.partner == 'B'] = pd.to_datetime(t[train.partner == 'B'], format='%Y-%m-%d %H:%M:%S')
tt[train.partner == 'C'] = pd.to_datetime(t[train.partner == 'C'], format='%Y-%m-%dT%H:%M:%SZ') + pd.Timedelta(hours=5, minutes=30)
print('\ndate range:', tt.min(), '->', tt.max())
train['hour'] = tt.dt.hour
print('\nmean delivery minutes by local hour:')
print(train.groupby('hour')['delivery_minutes'].mean().round(1).to_string())

# --- Step 5: how far is the drop? straight-line distance in km ----------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))
train['km'] = haversine(train.restaurant_lat, train.restaurant_lon, train.drop_lat, train.drop_lon)
print('\ncorrelation between straight-line km and delivery minutes: %.3f' % train['km'].corr(y))
print('(a perfect straight line would be 1.0 - the gap is what the rest of the project is about)')

# --- Step 6: messy categories. Same thing, many spellings ---------------------
print('\npayment_method has', train.payment_method.nunique(), 'spellings:', train.payment_method.value_counts().to_dict())
print('rider_vehicle has', train.rider_vehicle.nunique(), 'spellings:', train.rider_vehicle.value_counts().to_dict())
veh = {'motorcycle': 'motorcycle', 'bike': 'motorcycle', 'scooter': 'scooter', 'scooty': 'scooter',
       'electric_scooter': 'e-scooter', 'ev': 'e-scooter', 'e-scooter': 'e-scooter', 'bicycle': 'bicycle', 'cycle': 'bicycle'}
train['vehicle'] = train.rider_vehicle.str.lower().map(veh)
print('\nafter lower-casing and merging synonyms -> 4 vehicles:')
print(train.groupby('vehicle')['delivery_minutes'].agg(['count', 'mean']).round(1))

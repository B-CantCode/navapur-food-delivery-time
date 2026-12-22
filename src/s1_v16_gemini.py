import time
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor

t0 = time.time()
print("=== v16: CONVERGED CATBOOST D6 (8000 ITERS) ===", flush=True)

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
n_train = len(train)
df = pd.concat([train.drop(columns=['delivery_minutes']), test], ignore_index=True)
y = train['delivery_minutes'].values.astype(np.float64)

s = df['order_time']
df['partner'] = 1
df.loc[s.str.match(r'^\d{2}-\d{2}-\d{4} \d{2}:\d{2}$'), 'partner'] = 0
df.loc[s.str.match(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$'), 'partner'] = 2
dt = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')
mA, mB, mC = df['partner']==0, df['partner']==1, df['partner']==2
dt[mA] = pd.to_datetime(df.loc[mA, 'order_time'], format='%d-%m-%Y %H:%M')
dt[mB] = pd.to_datetime(df.loc[mB, 'order_time'], format='%Y-%m-%d %H:%M:%S')
dt[mC] = pd.to_datetime(df.loc[mC, 'order_time'], format='%Y-%m-%dT%H:%M:%SZ') + pd.Timedelta(hours=5, minutes=30)

df['ts'] = dt.astype('int64') // 10**9
df['hour'] = dt.dt.hour
df['minute'] = dt.dt.minute
df['hour_f'] = df['hour'] + df['minute'] / 60.0
df['dow'] = dt.dt.dayofweek
df['is_weekend'] = (df['dow'] >= 5).astype(np.int8)
df['day_idx'] = (dt.dt.normalize() - pd.Timestamp('2026-10-01')).dt.days
df['dh'] = df['day_idx'] * 24 + df['hour']

vmap = {'EV':0,'E-SCOOTER':0,'electric_scooter':0,'Bike':1,'MOTORCYCLE':1,'motorcycle':1,'Cycle':2,'BICYCLE':2,'bicycle':2,'Scooty':3,'SCOOTER':3,'scooter':3}
df['veh'] = df['rider_vehicle'].map(vmap)
pmap = {'CARD':0,'Card':0,'card':0,'UPI':1,'upi':1,'WALLET':2,'Wallet':2,'wallet':2,'COD':3,'CASH_ON_DELIVERY':3,'cash':3}
df['pay'] = df['payment_method'].map(pmap)
df['is_cod'] = (df['pay'] == 3).astype(np.float64)
cmap = {c: i for i, c in enumerate(sorted(df['cuisine'].unique()))}
df['cuis'] = df['cuisine'].map(cmap)

LAT0, LON0 = 16.52, 75.04
SCALE_Y, SCALE_X = 111.0, 111.0 * np.cos(np.radians(LAT0))
df['rx'] = (df['restaurant_lon'] - LON0) * SCALE_X
df['ry'] = (df['restaurant_lat'] - LAT0) * SCALE_Y
df['dx'] = (df['drop_lon'] - LON0) * SCALE_X
df['dy'] = (df['drop_lat'] - LAT0) * SCALE_Y

rest_id = np.full(len(df), -1, dtype=np.int32)
next_rid = 0
for c_val in df['cuis'].unique():
    idx = np.where(df['cuis'].values == c_val)[0]
    pts = df.iloc[idx][['rx', 'ry']].values
    pairs = cKDTree(pts).query_pairs(r=0.05, output_type='ndarray')
    if len(pairs) > 0:
        row = np.concatenate([pairs[:,0], pairs[:,1]])
        col = np.concatenate([pairs[:,1], pairs[:,0]])
        adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(len(idx), len(idx)))
        n_comp, labels = connected_components(adj, directed=False)
    else:
        n_comp = len(idx); labels = np.arange(n_comp)
    rest_id[idx] = labels + next_rid; next_rid += n_comp
df['rest_id'] = rest_id
df['rest_cx'] = df.groupby('rest_id')['rx'].transform('mean')
df['rest_cy'] = df.groupby('rest_id')['ry'].transform('mean')
df['rest_clat'] = df.groupby('rest_id')['restaurant_lat'].transform('mean')
df['rest_clon'] = df.groupby('rest_id')['restaurant_lon'].transform('mean')
df['rest_cnt'] = df.groupby('rest_id')['ts'].transform('count')

qx = np.round(df['dx'].values / 0.01).astype(np.int32)
qy = np.round(df['dy'].values / 0.01).astype(np.int32)
q_keys = qx.astype(np.int64) * 100000 + qy.astype(np.int64)
uniq_k, inv_idx = np.unique(q_keys, return_inverse=True)
ux = (uniq_k // 100000) * 0.01
uy = (uniq_k % 100000) * 0.01
pairs_u = cKDTree(np.column_stack([ux, uy])).query_pairs(r=0.04, output_type='ndarray')
row = np.concatenate([pairs_u[:,0], pairs_u[:,1]])
col = np.concatenate([pairs_u[:,1], pairs_u[:,0]])
adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(len(uniq_k), len(uniq_k)))
n_dcomp, u_labels = connected_components(adj, directed=False)
df['drop_id'] = u_labels[inv_idx].astype(np.int32)
df['drop_cx'] = df.groupby('drop_id')['dx'].transform('mean')
df['drop_cy'] = df.groupby('drop_id')['dy'].transform('mean')
df['drop_clat'] = df.groupby('drop_id')['drop_lat'].transform('mean')
df['drop_clon'] = df.groupby('drop_id')['drop_lon'].transform('mean')
df['drop_cnt'] = df.groupby('drop_id')['ts'].transform('count')

rm = np.load('artifacts/river_model_v3.npz')
rlat_knots, knot_lons = rm['rlat_knots'], rm['knot_lons']
bridge_lats, bridge_lons = rm['bridge_lats'], rm['bridge_lons']
bx = (bridge_lons - LON0) * SCALE_X
by = (bridge_lats - LAT0) * SCALE_Y
s_r = df['rest_clon'].values - np.interp(df['rest_clat'].values, rlat_knots, knot_lons)
s_d = df['drop_clon'].values - np.interp(df['drop_clat'].values, rlat_knots, knot_lons)
cross = ((s_r > 0) != (s_d > 0))
df['dist_km'] = np.sqrt((df['drop_cx']-df['rest_cx'])**2 + (df['drop_cy']-df['rest_cy'])**2)
bd = np.sqrt((df['rest_cx'].values[:,None]-bx[None,:])**2 + (df['rest_cy'].values[:,None]-by[None,:])**2) + \
     np.sqrt((df['drop_cx'].values[:,None]-bx[None,:])**2 + (df['drop_cy'].values[:,None]-by[None,:])**2)
df['cross_river'] = cross.astype(np.int8)
df['road_dist_km'] = np.where(cross, bd.min(axis=1), df['dist_km'].values)
df['detour_km'] = df['road_dist_km'] - df['dist_km']
bd_sort = np.sort(bd, axis=1)
df['bridge_gap_km'] = np.where(cross, bd_sort[:, 1] - bd_sort[:, 0], 0.0)
df['bridge_id'] = np.where(cross, bd.argmin(axis=1)+1, 0).astype(np.int8)
df['bridge_dir'] = np.where(cross, np.where(s_r > 0, 1, -1), 0).astype(np.int8)
df['s_rest_river'] = s_r * SCALE_X
df['s_drop_river'] = s_d * SCALE_X
df['min_s_river'] = np.minimum(np.abs(df['s_rest_river']), np.abs(df['s_drop_river']))
df['angle_rad'] = np.arctan2(df['drop_cy']-df['rest_cy'], df['drop_cx']-df['rest_cx'])
for bi in range(3):
    df[f'd_rest_to_b{bi+1}'] = np.sqrt((df['rest_cx']-bx[bi])**2 + (df['rest_cy']-by[bi])**2)
    df[f'd_drop_to_b{bi+1}'] = np.sqrt((df['drop_cx']-bx[bi])**2 + (df['drop_cy']-by[bi])**2)

all_ts = df[['rest_id', 'ts', 'items_count']].sort_values(['rest_id', 'ts']).reset_index()
ts_arr, rid_arr, it_arr, orig_idx = all_ts['ts'].values, all_ts['rest_id'].values, all_ts['items_count'].values, all_ts['index'].values
rest_exp_15m = np.zeros(len(df), dtype=np.float32)
rest_exp_30m = np.zeros(len(df), dtype=np.float32)
rest_exp_it_15m = np.zeros(len(df), dtype=np.float32)
rest_prev_15m = np.zeros(len(df), dtype=np.float32)
rest_prev_30m = np.zeros(len(df), dtype=np.float32)
rest_next_15m = np.zeros(len(df), dtype=np.float32)
rest_dt_prev = np.full(len(df), 9999.0, dtype=np.float32)
rest_dt_next = np.full(len(df), 9999.0, dtype=np.float32)
for i in range(len(df)):
    if i > 0 and rid_arr[i] == rid_arr[i-1]:
        dt_s = ts_arr[i] - ts_arr[i-1]
        rest_dt_prev[orig_idx[i]] = dt_s / 60.0
        rest_exp_15m[orig_idx[i]] = (rest_exp_15m[orig_idx[i-1]] + 1.0) * np.exp(-dt_s / 900.0)
        rest_exp_30m[orig_idx[i]] = (rest_exp_30m[orig_idx[i-1]] + 1.0) * np.exp(-dt_s / 1800.0)
        rest_exp_it_15m[orig_idx[i]] = (rest_exp_it_15m[orig_idx[i-1]] + it_arr[i-1]) * np.exp(-dt_s / 900.0)
        j = i - 1; c15 = 0; c30 = 0
        while j >= 0 and rid_arr[j] == rid_arr[i] and ts_arr[i] - ts_arr[j] <= 1800:
            c30 += 1
            if ts_arr[i] - ts_arr[j] <= 900: c15 += 1
            j -= 1
        rest_prev_15m[orig_idx[i]] = c15
        rest_prev_30m[orig_idx[i]] = c30
    if i < len(df)-1 and rid_arr[i] == rid_arr[i+1]:
        rest_dt_next[orig_idx[i]] = (ts_arr[i+1] - ts_arr[i]) / 60.0
        j = i + 1; c15 = 0
        while j < len(df) and rid_arr[j] == rid_arr[i] and ts_arr[j] - ts_arr[i] <= 900:
            c15 += 1; j += 1
        rest_next_15m[orig_idx[i]] = c15
df['rest_exp_15m'] = rest_exp_15m
df['rest_exp_30m'] = rest_exp_30m
df['rest_exp_it_15m'] = rest_exp_it_15m
df['rest_prev_15m'] = rest_prev_15m
df['rest_prev_30m'] = rest_prev_30m
df['rest_next_15m'] = rest_next_15m
df['rest_dt_prev'] = np.log1p(np.clip(rest_dt_prev, 0, 1000))
df['rest_dt_next'] = np.log1p(np.clip(rest_dt_next, 0, 1000))

ts_all_s = np.sort(df['ts'].values)
df['city_pm_30m'] = np.searchsorted(ts_all_s, df['ts'].values + 1800, 'right') - np.searchsorted(ts_all_s, df['ts'].values - 1800, 'left')
df['city_pm_60m'] = np.searchsorted(ts_all_s, df['ts'].values + 3600, 'right') - np.searchsorted(ts_all_s, df['ts'].values - 3600, 'left')
df['dh_cnt'] = df.groupby('dh')['ts'].transform('count')

df['rider_sig'] = df['partner'].astype(str) + '_' + df['veh'].astype(str) + '_' + df['rider_age'].fillna(-1).astype(int).astype(str)
df['rider_sig_id'] = df['rider_sig'].map({k:i for i,k in enumerate(df['rider_sig'].unique())})
df['rider_sig_rat'] = df['rider_sig'] + '_' + df['rider_rating'].round(1).astype(str)
df['rider_sig_rat_id'] = df['rider_sig_rat'].map({k:i for i,k in enumerate(df['rider_sig_rat'].unique())})
n_rs, n_rsr = df['rider_sig_id'].max()+1, df['rider_sig_rat_id'].max()+1

def fit_als(tr_idx, y_tr, n_iter=12, drop_reg=10.0):
    rid = df['rest_id'].values[tr_idx]; did = df['drop_id'].values[tr_idx]
    day = df['day_idx'].values[tr_idx]; hr = df['hour'].values[tr_idx]
    veh = df['veh'].values[tr_idx]; rd = df['road_dist_km'].values[tr_idx]
    rs = df['rider_sig_id'].values[tr_idx]; rsr = df['rider_sig_rat_id'].values[tr_idx]
    q = df['rest_exp_15m'].values[tr_idx]; it = df['items_count'].values[tr_idx]
    pt = df['partner'].values[tr_idx]; cod = df['is_cod'].values[tr_idx]
    rest_b = np.full(next_rid, 14.0); drop_b = np.zeros(n_dcomp)
    vp = np.array([6.0, 4.3, 8.5, 5.1])
    rs_p = np.zeros(n_rs); rsr_p = np.zeros(n_rsr); hm = np.ones(24); dm = np.ones(120)
    qc, ic, cc, pb = 4.5, 1.1, 1.5, np.zeros(3)
    for _ in range(n_iter):
        tm = hm[hr]*dm[day]
        trav = rd*(vp[veh]+rs_p[rs]+rsr_p[rsr])*tm
        rest_b = (np.bincount(rid, weights=y_tr-trav-qc*q-ic*it-cc*cod-pb[pt]-drop_b[did], minlength=next_rid)+42)/(np.bincount(rid, minlength=next_rid)+3)
        drop_b = np.bincount(did, weights=y_tr-trav-rest_b[rid]-qc*q-ic*it-cc*cod-pb[pt], minlength=n_dcomp)/(np.bincount(did, minlength=n_dcomp)+drop_reg)
        rem_l = y_tr - trav - rest_b[rid] - drop_b[did]
        qc = np.clip(np.sum(q*(rem_l-ic*it-cc*cod-pb[pt]))/(np.sum(q**2)+10), 0, 10)
        ic = np.clip(np.sum(it*(rem_l-qc*q-cc*cod-pb[pt]))/(np.sum(it**2)+10), 0, 5)
        cc = np.clip(np.sum(cod*(rem_l-qc*q-ic*it-pb[pt]))/(np.sum(cod**2)+10), -2, 6)
        for p in range(3): pb[p] = np.mean(rem_l[pt==p]-qc*q[pt==p]-ic*it[pt==p]-cc*cod[pt==p])
        pb -= pb.mean()
        rem = y_tr - rest_b[rid] - drop_b[did] - qc*q - ic*it - cc*cod - pb[pt]
        ed = rd*tm
        for v in range(4):
            m = veh==v
            vp[v] = np.clip(np.sum(ed[m]*(rem[m]-ed[m]*(rs_p[rs[m]]+rsr_p[rsr[m]])))/(np.sum(ed[m]**2)+1), 1.5, 15)
        rem_r = rem - ed*vp[veh]
        rs_p = np.clip(np.bincount(rs, weights=ed*rem_r, minlength=n_rs)/(np.bincount(rs, weights=ed**2, minlength=n_rs)+100), -5, 8)
        rem_rr = rem_r - ed*rs_p[rs]
        rsr_p = np.clip(np.bincount(rsr, weights=ed*rem_rr, minlength=n_rsr)/(np.bincount(rsr, weights=ed**2, minlength=n_rsr)+150), -5, 8)
        bt = np.maximum(rd*(vp[veh]+rs_p[rs]+rsr_p[rsr]), 0.1)
        hm = np.clip((np.bincount(hr, weights=bt*dm[day]*rem, minlength=24)+30)/(np.bincount(hr, weights=(bt*dm[day])**2, minlength=24)+30), 0.6, 1.8)
        mm = hm.mean(); hm /= mm; vp *= mm; rs_p *= mm; rsr_p *= mm
        dm = np.clip((np.bincount(day, weights=bt*hm[hr]*rem, minlength=120)+30)/(np.bincount(day, weights=(bt*hm[hr])**2, minlength=120)+30), 0.6, 2.2)
    return dict(rest_b=rest_b, drop_b=drop_b, vp=vp, rs_p=rs_p, rsr_p=rsr_p, hm=hm, dm=dm, qc=qc, ic=ic, cc=cc, pb=pb)

def eval_als(p, idx):
    rid = df['rest_id'].values[idx]; did = df['drop_id'].values[idx]
    day = df['day_idx'].values[idx]; hr = df['hour'].values[idx]
    veh = df['veh'].values[idx]; rd = df['road_dist_km'].values[idx]
    rs = df['rider_sig_id'].values[idx]; rsr = df['rider_sig_rat_id'].values[idx]
    q = df['rest_exp_15m'].values[idx]; it = df['items_count'].values[idx]
    pt = df['partner'].values[idx]; cod = df['is_cod'].values[idx]
    trav = rd*(p['vp'][veh]+p['rs_p'][rs]+p['rsr_p'][rsr])*p['hm'][hr]*p['dm'][day]
    pred = p['rest_b'][rid] + p['drop_b'][did] + p['qc']*q + p['ic']*it + p['cc']*cod + p['pb'][pt] + trav
    return pred, p['rest_b'][rid], p['drop_b'][did], p['vp'][veh], p['rs_p'][rs], p['rsr_p'][rsr], p['hm'][hr], p['dm'][day], trav

def rmse(a, b): return np.sqrt(np.mean((a - b)**2))

kf = KFold(n_splits=5, shuffle=True, random_state=42)
tr_idx_all = np.arange(n_train)
te_idx_all = np.arange(n_train, len(df))

oof_als = np.zeros(n_train); pred_als = np.zeros(len(test))
als_cols_tr = np.zeros((n_train, 9), dtype=np.float32)
als_cols_te = np.zeros((len(test), 9), dtype=np.float32)
for fold, (tr_i, va_i) in enumerate(kf.split(tr_idx_all)):
    p = fit_als(tr_i, y[tr_i], n_iter=12, drop_reg=10.0)
    vals_va = eval_als(p, va_i); vals_te = eval_als(p, te_idx_all)
    oof_als[va_i] = vals_va[0]; pred_als += vals_te[0] / 5.0
    for j in range(9):
        als_cols_tr[va_i, j] = vals_va[j]
        als_cols_te[:, j] += vals_te[j] / 5.0

res_oof = y - oof_als
base_cols = [
    'partner', 'veh', 'pay', 'is_cod', 'cuis', 'hour', 'hour_f', 'dow', 'is_weekend', 'day_idx',
    'rider_age', 'rider_rating', 'restaurant_rating', 'items_count', 'order_value',
    'rx', 'ry', 'dx', 'dy', 'rest_cx', 'rest_cy', 'drop_cx', 'drop_cy',
    'rest_cnt', 'drop_cnt', 'dist_km', 'road_dist_km', 'detour_km', 'bridge_gap_km',
    'cross_river', 'bridge_id', 'bridge_dir', 's_rest_river', 's_drop_river', 'min_s_river', 'angle_rad',
    'd_rest_to_b1', 'd_rest_to_b2', 'd_rest_to_b3', 'd_drop_to_b1', 'd_drop_to_b2', 'd_drop_to_b3',
    'rest_exp_15m', 'rest_exp_30m', 'rest_exp_it_15m', 'rest_prev_15m', 'rest_prev_30m',
    'rest_next_15m', 'rest_dt_prev', 'rest_dt_next', 'city_pm_30m', 'city_pm_60m', 'dh_cnt'
]
X_all_tr = np.hstack([df[base_cols].values[:n_train].astype(np.float32), als_cols_tr])
X_all_te = np.hstack([df[base_cols].values[n_train:].astype(np.float32), als_cols_te])

# Save matrices so v17 loads instantly!
np.savez('work/v16_features.npz', X_all_tr=X_all_tr, X_all_te=X_all_te, oof_als=oof_als, pred_als=pred_als,
         rsr_day_id=np.unique(df['rider_sig_rat'].values + '_' + df['day_idx'].astype(str).values, return_inverse=True)[1])

oof_cb6 = np.zeros(n_train); pred_cb6 = np.zeros(len(test))
for fold, (tr_i, va_i) in enumerate(kf.split(tr_idx_all)):
    ft0 = time.time()
    cb6 = CatBoostRegressor(
        iterations=8000, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
        loss_function='RMSE', eval_metric='RMSE', thread_count=8,
        random_seed=1100+fold, verbose=0
    )
    cb6.fit(X_all_tr[tr_i], res_oof[tr_i], eval_set=(X_all_tr[va_i], res_oof[va_i]), early_stopping_rounds=200, verbose=False)
    p6 = oof_als[va_i] + cb6.predict(X_all_tr[va_i])
    oof_cb6[va_i] = p6; pred_cb6 += (pred_als + cb6.predict(X_all_te)) / 5.0
    print(f"  Fold {fold} ({time.time()-ft0:.1f}s) | CB6_8k({cb6.get_best_iteration()}): {rmse(y[va_i], p6):.4f}", flush=True)

print(f"\nFull 5-Fold OOF CB6_8k RMSE: {rmse(y, oof_cb6):.4f} (was 5.2198 at 4500 iters!)", flush=True)
np.savez('work/v16_cb6_preds.npz', oof_cb6_8k=oof_cb6, pred_cb6_8k=pred_cb6)
print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)

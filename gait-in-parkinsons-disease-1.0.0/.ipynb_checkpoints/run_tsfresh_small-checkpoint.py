import os
import glob
import numpy as np
import pandas as pd

def list_signal_files(data_dir):
    files = glob.glob(os.path.join(data_dir, '*.txt'))
    files = [f for f in files if os.path.basename(f).lower() not in ('demographics.txt','format.txt','sha256sums.txt')]
    files = sorted(files)
    return files


def read_signal(fpath):
    arr = np.loadtxt(fpath)
    if arr.ndim == 1:
        sig = arr
    else:
        if arr.shape[1] >= 19:
            total = arr[:,17] + arr[:,18]
            sig = total
        else:
            sig = arr[:,1]
    return sig


def build_long_df(data_dir):
    files = list_signal_files(data_dir)
    rows = []
    for f in files:
        try:
            sig = read_signal(f).astype(float)
        except Exception as e:
            print('skip', f, e)
            continue
        sid = os.path.splitext(os.path.basename(f))[0]
        times = np.arange(len(sig))
        df = pd.DataFrame({'id': sid, 'time': times, 'signal': sig})
        rows.append(df)
    if len(rows) == 0:
        raise RuntimeError('No signals found')
    df_long = pd.concat(rows, ignore_index=True)
    return df_long


def main():
    DATA_DIR = r'C:\Users\anoup\Desktop\Time Series Project\Time-Series\gait-in-parkinsons-disease-1.0.0'
    print('Building long-format dataframe from data dir:', DATA_DIR)
    df_long = build_long_df(DATA_DIR)
    print('Built df_long with rows=', len(df_long), 'unique ids=', df_long['id'].nunique())

    try:
        from tsfresh import extract_features
        from tsfresh.feature_extraction import MinimalFCParameters
        from tsfresh.utilities.dataframe_functions import impute
    except Exception as e:
        print('tsfresh not available:', e)
        raise

    print('Extracting TSFresh Minimal features (this can take a few minutes)...')
    params = MinimalFCParameters()
    feat = extract_features(df_long, column_id='id', column_sort='time', column_value='signal', default_fc_parameters=params, n_jobs=1)
    print('Raw features shape:', feat.shape)
    # impute
    try:
        impute(feat)
    except Exception as e:
        print('tsfresh impute failed:', e)
    # drop columns with any NaN
    feat = feat.dropna(axis=1, how='any')
    print('After dropping NaN columns, features shape:', feat.shape)
    feat.index = feat.index.astype(str)

    feat_csv = os.path.join(DATA_DIR, 'features_tsfresh_minimal.csv')
    feat.to_csv(feat_csv)
    print('Saved features to', feat_csv)

    # merge labels
    labels_path = os.path.join(DATA_DIR, 'labels.csv')
    if not os.path.exists(labels_path):
        raise RuntimeError('labels.csv missing; run generate_labels.py')
    labels = pd.read_csv(labels_path, dtype={'id':str}).set_index('id')
    merged = feat.join(labels[['label','weight']], how='inner')
    merged = merged.dropna(subset=['label'])
    y = merged['label'].astype(int)
    X = merged.drop(columns=['label','weight'])
    print('Merged X shape:', X.shape, 'y distribution:\n', y.value_counts())

    # classifiers
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.model_selection import StratifiedKFold, cross_validate
    import numpy as np

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'acc': 'accuracy', 'roc_auc': 'roc_auc'}

    results = {}
    pipe_rf = Pipeline([('scaler', StandardScaler()), ('rf', RandomForestClassifier(n_estimators=200, random_state=42))])
    print('Running RandomForest CV...')
    scores = cross_validate(pipe_rf, X, y, cv=skf, scoring=scoring)
    results['RandomForest'] = {k: float(np.mean(v)) for k,v in scores.items()}

    pipe_svm_rbf = Pipeline([('scaler', StandardScaler()), ('svm', SVC(kernel='rbf', probability=True))])
    print('Running SVM-RBF CV...')
    scores = cross_validate(pipe_svm_rbf, X, y, cv=skf, scoring=scoring)
    results['SVM-RBF'] = {k: float(np.mean(v)) for k,v in scores.items()}

    pipe_svm_lin = Pipeline([('scaler', StandardScaler()), ('svm', SVC(kernel='linear', probability=True))])
    print('Running SVM-Linear CV...')
    scores = cross_validate(pipe_svm_lin, X, y, cv=skf, scoring=scoring)
    results['SVM-Linear'] = {k: float(np.mean(v)) for k,v in scores.items()}

    print('\nCV Results:')
    for k,v in results.items():
        print(k, v)

    # save merged features
    merged_csv = os.path.join(DATA_DIR, 'features_tsfresh_minimal_merged.csv')
    merged.to_csv(merged_csv)
    print('Saved merged features+labels to', merged_csv)

if __name__ == '__main__':
    main()


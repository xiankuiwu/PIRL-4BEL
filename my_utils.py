import numpy as np

def split_data(feature, target, lookback):
    data_raw = feature
    target_raw = target

    data = []
    target_data = []


    for index in range(len(data_raw) - lookback):
        data.append(data_raw[index: index + lookback])
        target_data.append(target_raw[index + lookback])  

    data = np.array(data)
    target_data = np.array(target_data)
    test_set_size = int(np.round(0.2 * data.shape[0]))
    train_set_size = data.shape[0] - test_set_size

    x_train = data[:train_set_size]
    y_train = target_data[:train_set_size]
    x_test = data[train_set_size:]
    y_test = target_data[train_set_size:]

    return x_train, y_train, x_test, y_test



def column_indices(df, colnames):

    return [df.columns.get_loc(c) for c in colnames if c in df.columns]
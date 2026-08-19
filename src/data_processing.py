import numpy as np
import pandas as pd
import pywt
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


class LithologyDataset(Dataset):
    """
    岩性分类数据集类
    """

    def __init__(self, features, labels):
        """
        输入参数：
        - features: np.ndarray, shape=(样本数, 窗口长度, 特征维度 + 小波特征维度)
        - labels: np.ndarray, shape=(样本数,)
        """
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def move_to_device(tensor, device):
    """
    将数据移动到指定设备（CPU/GPU）

    输入参数：
    - tensor: np.ndarray 或 torch.Tensor
    - device: torch.device

    输出参数：
    - torch.Tensor
    """
    if isinstance(tensor, np.ndarray):
        tensor = torch.tensor(tensor, dtype=torch.float32)
    return tensor.to(device)


def calculate_global_statistics(wells_data, feature_cols):
    """
    计算多井全局统计量（用于鲁棒缩放）

    输入参数：
    - wells_data: list[pd.DataFrame], 每口井数据
    - feature_cols: list[str], 参与缩放的特征列

    输出参数：
    - median: np.ndarray, shape=(特征维度,)
    - iqr: np.ndarray, shape=(特征维度,)
    """
    all_features = [well[feature_cols].values for well in wells_data]
    combined = np.concatenate(all_features, axis=0)
    median = np.median(combined, axis=0)
    q75 = np.percentile(combined, 75, axis=0)
    q25 = np.percentile(combined, 25, axis=0)
    iqr = q75 - q25
    iqr[iqr == 0] = 1e-8
    return median, iqr


def apply_wavelet_transform(window_features, wavelet='sym8', level=3):
    """
    对单窗口特征做小波分解

    输入参数：
    - window_features: np.ndarray, shape=(窗口长度, 特征维度)
    - wavelet: str, 小波基函数
    - level: int, 分解层数

    输出参数：
    - wavelet_features: np.ndarray, shape=(窗口长度, 特征维度 * (level+1))
    """
    n_samples, n_features = window_features.shape
    wavelet_features_list = []

    for i in range(n_features):
        coeffs = pywt.wavedec(window_features[:, i], wavelet, level=level)
        coeffs_padded = []
        for c in coeffs:
            if len(c) < n_samples:
                c = np.pad(c, (0, n_samples - len(c)), mode='edge')
            coeffs_padded.append(c)
        wavelet_features_list.append(np.stack(coeffs_padded, axis=1))  # shape=(窗口长度, level+1)

    wavelet_features = np.concatenate(wavelet_features_list, axis=1)
    return wavelet_features


def process_single_well(raw_data, feature_cols, label_col, depth_col,
                        window_size, median, iqr,
                        wavelet='sym8', level=3):
    """
    处理单井数据，生成模型输入矩阵

    输入参数：
    - raw_data: pd.DataFrame, 单井原始数据
    - feature_cols: list[str], 特征列
    - label_col: str, 标签列
    - depth_col: str, 深度列
    - window_size: int, 滑动窗口长度
    - median: np.ndarray, 全局中值, shape=(特征维度,)
    - iqr: np.ndarray, 全局四分位差, shape=(特征维度,)
    - wavelet: str, 小波基函数
    - level: int, 小波分解层数

    输出参数：
    - X_windows: np.ndarray, shape=(样本数, 窗口长度, 特征维度 + 特征维度*(level+1))
    - y_labels: np.ndarray, shape=(样本数,)
    - depths: np.ndarray, shape=(样本数,)
    """
    features = raw_data[feature_cols].values
    labels = raw_data[label_col].values
    depths = raw_data[depth_col].values

    # 鲁棒缩放
    features_scaled = (features - median) / iqr

    X_windows, y_labels, depths_list = [], [], []
    n_samples = features.shape[0]

    for i in range(window_size - 1, n_samples):
        window = features_scaled[i - window_size + 1:i + 1, :]
        wavelet_feats = apply_wavelet_transform(window, wavelet, level)
        combined = np.concatenate([window, wavelet_feats], axis=1)
        X_windows.append(combined)
        y_labels.append(labels[i])
        depths_list.append(depths[i])

    return np.array(X_windows), np.array(y_labels), np.array(depths_list)


def create_loader(features, labels, batch_size, shuffle=True, device=None):
    """
    创建DataLoader

    输入参数：
    - features: np.ndarray, shape=(样本数, 窗口长度, 特征维度 + 小波特征)
    - labels: np.ndarray, shape=(样本数,)
    - batch_size: int
    - shuffle: bool
    - device: torch.device

    输出参数：
    - DataLoader
    """
    features_tensor = move_to_device(features, device)
    labels_tensor = torch.tensor(labels, dtype=torch.int64).to(device)
    dataset = LithologyDataset(features_tensor.cpu().numpy(), labels_tensor.cpu().numpy())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=True)


def process_train_val_data(train_wells, val_wells,
                           label_col, depth_col, drop_col, window_size,
                           train_batch_size, val_batch_size,
                           wavelet='sym8', level=3, split_mode="well-based",
                           val_size=0.2, random_state=42, device=None):
    """
    处理训练和验证数据，支持两种模式

    输入参数：
    - train_wells: list[pd.DataFrame], 训练井数据
    - val_wells: list[pd.DataFrame], 验证井数据（well-based）或额外训练井（sample-based）
    - label_col: str
    - depth_col: str
    - drop_col: str, 不参与训练的列
    - window_size: int, 滑动窗口长度
    - train_batch_size: int
    - val_batch_size: int
    - wavelet: str
    - level: int
    - split_mode: str, "well-based" 或 "sample-based"
    - val_size: float
    - random_state: int
    - device: torch.device

    输出参数：
    - train_loader: DataLoader
    - val_loader: DataLoader
    - train_depths: np.ndarray
    - val_depths: np.ndarray
    - median: np.ndarray, 训练集全局中值
    - iqr: np.ndarray, 训练集全局四分位差
    - feature_cols: list[str]
    """
    exclude_cols = [label_col, 'well_id'] + drop_col
    feature_cols = [col for col in train_wells[0].columns if col not in exclude_cols]

    if split_mode == "well-based":
        median, iqr = calculate_global_statistics(train_wells, feature_cols)
        # 训练集
        train_features, train_labels, train_depths = [], [], []
        for well in train_wells:
            X, y, depths = process_single_well(well, feature_cols, label_col, depth_col,
                                               window_size, median, iqr, wavelet, level)
            train_features.append(X)
            train_labels.append(y)
            train_depths.append(depths)
        combined_train_X = np.concatenate(train_features, axis=0)
        combined_train_y = np.concatenate(train_labels, axis=0)
        combined_train_depths = np.concatenate(train_depths, axis=0)

        # 关键修改：拼接后对训练数据进行全局打乱
        np.random.seed(random_state)
        shuffle_indices = np.random.permutation(len(combined_train_X))
        combined_train_X = combined_train_X[shuffle_indices]
        combined_train_y = combined_train_y[shuffle_indices]
        combined_train_depths = combined_train_depths[shuffle_indices]

        # 验证集
        val_features, val_labels, val_depths = [], [], []
        for well in val_wells:
            X, y, depths = process_single_well(well, feature_cols, label_col, depth_col,
                                               window_size, median, iqr, wavelet, level)
            val_features.append(X)
            val_labels.append(y)
            val_depths.append(depths)
        combined_val_X = np.concatenate(val_features, axis=0)
        combined_val_y = np.concatenate(val_labels, axis=0)
        combined_val_depths = np.concatenate(val_depths, axis=0)
    elif split_mode == "sample-based":
        all_wells = train_wells + val_wells
        median, iqr = calculate_global_statistics(all_wells, feature_cols)
        all_features, all_labels, all_depths = [], [], []
        for well in all_wells:
            X, y, depths = process_single_well(well, feature_cols, label_col, depth_col,
                                               window_size, median, iqr, wavelet, level)
            all_features.append(X)
            all_labels.append(y)
            all_depths.append(depths)
        combined_X = np.concatenate(all_features, axis=0)
        combined_y = np.concatenate(all_labels, axis=0)
        combined_depths = np.concatenate(all_depths, axis=0)

        # 关键修改：拼接后先打乱再划分训练验证集
        np.random.seed(random_state)
        shuffle_indices = np.random.permutation(len(combined_X))
        combined_X = combined_X[shuffle_indices]
        combined_y = combined_y[shuffle_indices]
        combined_depths = combined_depths[shuffle_indices]

        combined_train_X, combined_val_X, combined_train_y, combined_val_y, combined_train_depths, combined_val_depths = train_test_split(
            combined_X, combined_y, combined_depths,
            test_size=val_size, random_state=random_state, stratify=combined_y
        )
    else:
        raise ValueError("split_mode must be 'well-based' or 'sample-based'")

    train_loader = create_loader(combined_train_X, combined_train_y, train_batch_size, shuffle=True, device=device)
    val_loader = create_loader(combined_val_X, combined_val_y, val_batch_size, shuffle=False, device=device)

    return train_loader, val_loader, combined_train_depths, combined_val_depths, median, iqr, feature_cols


def process_test_well(test_well_data, label_col, depth_col, feature_cols,
                      window_size, median, iqr, wavelet='sym8', level=3,
                      batch_size=32, device=None):
    """
    处理测试井数据

    输入参数：
    - test_well_data: pd.DataFrame
    - label_col: str
    - depth_col: str
    - feature_cols: list[str]
    - window_size: int
    - median: np.ndarray, 训练集全局中值
    - iqr: np.ndarray, 训练集全局四分位差
    - wavelet: str
    - level: int
    - batch_size: int
    - device: torch.device

    输出参数：
    - test_loader: DataLoader
    - depths_test: np.ndarray
    """
    X_test, y_test, depths_test = process_single_well(
        test_well_data, feature_cols, label_col, depth_col,
        window_size, median, iqr, wavelet, level
    )
    test_loader = create_loader(X_test, y_test, batch_size, shuffle=False, device=device)
    return test_loader, depths_test


def load_data(file_path):
    """
    加载单井数据

    输入参数：
    - file_path: str, csv文件路径

    输出参数：
    - pd.DataFrame
    """
    df = pd.read_csv(file_path)
    return df
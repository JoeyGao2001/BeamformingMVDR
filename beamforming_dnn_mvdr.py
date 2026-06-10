import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split


# =========================
# 1. 基本参数设置
# =========================

M = 8
d = 0.5

num_samples = 4000
batch_size = 64
epochs = 80
learning_rate = 8e-4

save_dir = "beamforming_results_improved"
os.makedirs(save_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Current device:", device)


# =========================
# 2. Numpy 版本导向矢量
# =========================

def steering_vector_np(theta_deg, M=8, d=0.5):
    theta = np.deg2rad(theta_deg)
    m = np.arange(M)
    a = np.exp(-1j * 2 * np.pi * d * m * np.sin(theta))
    return a.reshape(-1, 1)


# =========================
# 3. Torch 版本导向矢量
# =========================

def steering_vector_torch(theta_deg_tensor, M=8, d=0.5):
    """
    theta_deg_tensor: shape = [B]
    return: shape = [B, M]
    """
    theta = theta_deg_tensor * np.pi / 180.0
    m = torch.arange(M, device=theta_deg_tensor.device).float().view(1, M)
    phase = -2 * np.pi * d * m * torch.sin(theta).view(-1, 1)
    a_real = torch.cos(phase)
    a_imag = torch.sin(phase)
    return torch.complex(a_real, a_imag)


# =========================
# 4. MVDR 权值计算
# =========================

def mvdr_weight(R, theta0_deg):
    a0 = steering_vector_np(theta0_deg, M, d)

    diagonal_loading = 1e-2 * np.trace(R).real / M * np.eye(M)
    R_loaded = R + diagonal_loading

    R_inv_a = np.linalg.solve(R_loaded, a0)
    denominator = np.conj(a0).T @ R_inv_a
    w = R_inv_a / denominator

    return w.reshape(-1)


# =========================
# 5. 生成单个样本
# =========================

def generate_one_sample():
    theta0 = np.random.uniform(-40, 40)
    thetai = np.random.uniform(-60, 60)

    while abs(thetai - theta0) < 20:
        thetai = np.random.uniform(-60, 60)

    snr_db = np.random.uniform(0, 20)
    inr_db = np.random.uniform(15, 35)

    signal_power = 10 ** (snr_db / 10)
    interference_power = 10 ** (inr_db / 10)
    noise_power = 1.0

    a0 = steering_vector_np(theta0, M, d)
    ai = steering_vector_np(thetai, M, d)

    R = (
        signal_power * (a0 @ np.conj(a0).T)
        + interference_power * (ai @ np.conj(ai).T)
        + noise_power * np.eye(M)
    )

    w = mvdr_weight(R, theta0)

    # 关键改进：对协方差矩阵做归一化，避免不同功率尺度导致 DNN 难训练
    R_norm = R / (np.trace(R).real / M)

    R_real = np.real(R_norm).flatten()
    R_imag = np.imag(R_norm).flatten()

    theta0_feature = np.array([theta0 / 90.0])
    thetai_feature = np.array([thetai / 90.0])

    x = np.concatenate(
        [R_real, R_imag, theta0_feature, thetai_feature],
        axis=0
    ).astype(np.float32)

    y = np.concatenate(
        [np.real(w), np.imag(w)],
        axis=0
    ).astype(np.float32)

    return x, y, theta0, thetai


# =========================
# 6. 数据集
# =========================

class BeamformingDataset(Dataset):
    def __init__(self, num_samples):
        self.inputs = []
        self.labels = []
        self.theta0s = []
        self.thetais = []

        for _ in range(num_samples):
            x, y, theta0, thetai = generate_one_sample()
            self.inputs.append(x)
            self.labels.append(y)
            self.theta0s.append(theta0)
            self.thetais.append(thetai)

        self.inputs = torch.tensor(np.array(self.inputs), dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.float32)
        self.theta0s = torch.tensor(np.array(self.theta0s), dtype=torch.float32)
        self.thetais = torch.tensor(np.array(self.thetais), dtype=torch.float32)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return (
            self.inputs[idx],
            self.labels[idx],
            self.theta0s[idx],
            self.thetais[idx]
        )


# =========================
# 7. 网络结构
# =========================

class BeamformingDNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(BeamformingDNN, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),

            nn.Linear(512, 512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.net(x)


# =========================
# 8. 权值实数形式转复数形式
# =========================

def real_to_complex_weight(y):
    """
    y: [B, 2M]
    return: [B, M] complex
    """
    w_real = y[:, :M]
    w_imag = y[:, M:]
    return torch.complex(w_real, w_imag)


# =========================
# 9. 强制目标方向无失真归一化
# =========================

def normalize_weight_to_target(w, theta0):
    """
    强制满足 w^H a(theta0) = 1
    w: [B, M] complex
    theta0: [B]
    """
    a0 = steering_vector_torch(theta0, M, d)
    response = torch.sum(torch.conj(w) * a0, dim=1, keepdim=True)

    # w_new = w / conj(response)
    w_norm = w / torch.conj(response + 1e-8)

    return w_norm


# =========================
# 10. 波束图损失
# =========================

def beam_pattern_loss(w_pred, w_true):
    """
    轻量版波束图损失：
    只在较少角度网格上约束 DNN 波束图接近 MVDR 波束图，降低显存和内存占用。
    """
    angle_grid = torch.linspace(-90, 90, 61, device=w_pred.device)

    loss_sum = 0.0

    for theta in angle_grid:
        theta_batch = theta.repeat(w_pred.shape[0])
        a = steering_vector_torch(theta_batch, M, d)

        resp_pred = torch.abs(torch.sum(torch.conj(w_pred) * a, dim=1))
        resp_true = torch.abs(torch.sum(torch.conj(w_true) * a, dim=1))

        loss_sum = loss_sum + torch.mean((resp_pred - resp_true) ** 2)

    return loss_sum / len(angle_grid)


# =========================
# 11. 总损失函数
# =========================

def total_loss_function(y_pred, y_true, theta0, thetai):
    w_pred = real_to_complex_weight(y_pred)
    w_true = real_to_complex_weight(y_true)

    # 对 DNN 输出权值做目标方向归一化
    w_pred = normalize_weight_to_target(w_pred, theta0)

    # 1. 权值损失
    weight_loss = torch.mean(torch.abs(w_pred - w_true) ** 2)

    # 2. 波束图损失
    pattern_loss = beam_pattern_loss(w_pred, w_true)

    # 3. 目标方向无失真约束
    a0 = steering_vector_torch(theta0, M, d)
    target_response = torch.sum(torch.conj(w_pred) * a0, dim=1)
    target_loss = torch.mean(torch.abs(target_response - 1.0) ** 2)

    # 4. 干扰方向抑制约束
    ai = steering_vector_torch(thetai, M, d)
    interference_response = torch.sum(torch.conj(w_pred) * ai, dim=1)
    interference_loss = torch.mean(torch.abs(interference_response) ** 2)

    loss = (
            0.5 * weight_loss
            + 0.3 * pattern_loss
            + 0.2 * target_loss
            + 3.0 * interference_loss
    )

    return loss


# =========================
# 12. 训练模型
# =========================

def train_model():
    print("Generating dataset...")
    dataset = BeamformingDataset(num_samples)

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size

    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    input_dim = 2 * M * M + 2
    output_dim = 2 * M

    model = BeamformingDNN(input_dim, output_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_losses = []
    test_losses = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0

        for x_batch, y_batch, theta0_batch, thetai_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            theta0_batch = theta0_batch.to(device)
            thetai_batch = thetai_batch.to(device)

            y_pred = model(x_batch)
            loss = total_loss_function(y_pred, y_batch, theta0_batch, thetai_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * x_batch.size(0)

        avg_train_loss = train_loss_sum / train_size
        train_losses.append(avg_train_loss)

        model.eval()
        test_loss_sum = 0.0

        with torch.no_grad():
            for x_batch, y_batch, theta0_batch, thetai_batch in test_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                theta0_batch = theta0_batch.to(device)
                thetai_batch = thetai_batch.to(device)

                y_pred = model(x_batch)
                loss = total_loss_function(y_pred, y_batch, theta0_batch, thetai_batch)

                test_loss_sum += loss.item() * x_batch.size(0)

        avg_test_loss = test_loss_sum / test_size
        test_losses.append(avg_test_loss)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Train Loss: {avg_train_loss:.6e}, "
                f"Test Loss: {avg_test_loss:.6e}"
            )

    model_path = os.path.join(save_dir, "beamforming_dnn_model_improved.pth")
    torch.save(model.state_dict(), model_path)
    print("Model saved to:", model_path)

    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Total Loss")
    plt.title("Training and Testing Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curve_improved.png"), dpi=300)
    plt.close()

    return model


# =========================
# 13. Numpy 波束图
# =========================

def beam_pattern_np(w, angle_grid):
    pattern = []
    w = w.reshape(-1, 1)

    for theta in angle_grid:
        a = steering_vector_np(theta, M, d)
        response = np.abs(np.conj(w).T @ a)[0, 0]
        pattern.append(response)

    pattern = np.array(pattern)
    pattern_db = 20 * np.log10(pattern / np.max(pattern) + 1e-12)

    return pattern_db


# =========================
# 14. 测试与绘图
# =========================

def evaluate_and_plot(model):
    model.eval()

    theta0 = 10
    thetai = -30
    snr_db = 10
    inr_db = 25

    signal_power = 10 ** (snr_db / 10)
    interference_power = 10 ** (inr_db / 10)
    noise_power = 1.0

    a0 = steering_vector_np(theta0, M, d)
    ai = steering_vector_np(thetai, M, d)

    R = (
        signal_power * (a0 @ np.conj(a0).T)
        + interference_power * (ai @ np.conj(ai).T)
        + noise_power * np.eye(M)
    )

    w_mvdr = mvdr_weight(R, theta0)

    R_norm = R / (np.trace(R).real / M)

    R_real = np.real(R_norm).flatten()
    R_imag = np.imag(R_norm).flatten()
    theta0_feature = np.array([theta0 / 90.0])
    thetai_feature = np.array([thetai / 90.0])

    x = np.concatenate(
        [R_real, R_imag, theta0_feature, thetai_feature],
        axis=0
    ).astype(np.float32)

    x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)
    theta0_tensor = torch.tensor([theta0], dtype=torch.float32).to(device)

    with torch.no_grad():
        y_pred = model(x_tensor)
        w_dnn_torch = real_to_complex_weight(y_pred)
        w_dnn_torch = normalize_weight_to_target(w_dnn_torch, theta0_tensor)

    w_dnn = w_dnn_torch.cpu().numpy().reshape(-1)

    angle_grid = np.linspace(-90, 90, 721)

    pattern_mvdr = beam_pattern_np(w_mvdr, angle_grid)
    pattern_dnn = beam_pattern_np(w_dnn, angle_grid)

    plt.figure()
    plt.plot(angle_grid, pattern_mvdr, label="MVDR")
    plt.plot(angle_grid, pattern_dnn, linestyle="--", label="DNN-Improved")
    plt.axvline(theta0, linestyle=":", label="Target Direction")
    plt.axvline(thetai, linestyle="-.", label="Interference Direction")
    plt.xlabel("Angle (degree)")
    plt.ylabel("Normalized Beam Pattern (dB)")
    plt.title("Beam Pattern Comparison")
    plt.ylim([-60, 5])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "beam_pattern_comparison_improved.png"), dpi=300)
    plt.close()

    plt.figure()
    plt.plot(angle_grid, pattern_mvdr, label="MVDR")
    plt.axvline(theta0, linestyle=":", label="Target Direction")
    plt.axvline(thetai, linestyle="-.", label="Interference Direction")
    plt.xlabel("Angle (degree)")
    plt.ylabel("Normalized Beam Pattern (dB)")
    plt.title("MVDR Beam Pattern")
    plt.ylim([-60, 5])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "mvdr_beam_pattern_improved.png"), dpi=300)
    plt.close()

    plt.figure()
    plt.plot(angle_grid, pattern_dnn, label="DNN-Improved")
    plt.axvline(theta0, linestyle=":", label="Target Direction")
    plt.axvline(thetai, linestyle="-.", label="Interference Direction")
    plt.xlabel("Angle (degree)")
    plt.ylabel("Normalized Beam Pattern (dB)")
    plt.title("DNN-Improved Beam Pattern")
    plt.ylim([-60, 5])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dnn_beam_pattern_improved.png"), dpi=300)
    plt.close()

    weight_mse = np.mean(np.abs(w_mvdr - w_dnn) ** 2)

    a0_test = steering_vector_np(theta0, M, d)
    ai_test = steering_vector_np(thetai, M, d)

    mvdr_target_response = np.abs(np.conj(w_mvdr.reshape(-1, 1)).T @ a0_test)[0, 0]
    dnn_target_response = np.abs(np.conj(w_dnn.reshape(-1, 1)).T @ a0_test)[0, 0]

    mvdr_interference_response = np.abs(np.conj(w_mvdr.reshape(-1, 1)).T @ ai_test)[0, 0]
    dnn_interference_response = np.abs(np.conj(w_dnn.reshape(-1, 1)).T @ ai_test)[0, 0]

    mvdr_interference_db = 20 * np.log10(mvdr_interference_response + 1e-12)
    dnn_interference_db = 20 * np.log10(dnn_interference_response + 1e-12)

    pattern_rmse = np.sqrt(np.mean((pattern_mvdr - pattern_dnn) ** 2))

    result_text = f"""Test scenario:
Target direction: {theta0} degree
Interference direction: {thetai} degree
SNR: {snr_db} dB
INR: {inr_db} dB

Weight MSE between MVDR and DNN-Improved: {weight_mse:.6e}

MVDR target response: {mvdr_target_response:.6e}
DNN target response: {dnn_target_response:.6e}

MVDR interference response: {mvdr_interference_response:.6e}
DNN interference response: {dnn_interference_response:.6e}

MVDR interference response: {mvdr_interference_db:.2f} dB
DNN interference response: {dnn_interference_db:.2f} dB

Beam pattern RMSE: {pattern_rmse:.6e}
"""

    print(result_text)

    with open(os.path.join(save_dir, "test_result_improved.txt"), "w", encoding="utf-8") as f:
        f.write(result_text)


# =========================
# 15. 主函数
# =========================

if __name__ == "__main__":
    model = train_model()
    evaluate_and_plot(model)

    print("All improved results have been saved in:", save_dir)
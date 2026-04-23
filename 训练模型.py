import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from rdkit import Chem
import numpy as np

# 导入 DGL-LifeSci 核心模块
from dgllife.utils import smiles_to_bigraph, CanonicalAtomFeaturizer, CanonicalBondFeaturizer
from dgllife.model import AttentiveFPPredictor


# ==========================================
# 1. 数据集定义与图特征化 (Data & Featurization)
# ==========================================
class RORytDataset(Dataset):
    def __init__(self, df):
        self.smiles = df['SMILES'].tolist()
        self.labels = df['Activity'].tolist()

        # 定义节点(原子)和边(化学键)的特征提取器
        self.node_featurizer = CanonicalAtomFeaturizer()
        self.edge_featurizer = CanonicalBondFeaturizer()

        self.graphs = []
        self.valid_labels = []

        print("正在将 SMILES 转换为 DGL 分子图，请稍候...")
        # 将 SMILES 转换为 DGL 分子图
        for i, sml in enumerate(self.smiles):
            g = smiles_to_bigraph(sml,
                                  node_featurizer=self.node_featurizer,
                                  edge_featurizer=self.edge_featurizer)
            if g is not None:
                self.graphs.append(g)
                self.valid_labels.append(self.labels[i])

        print(f"成功转换 {len(self.graphs)} 个分子图。")

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.smiles[idx], self.graphs[idx], torch.tensor(self.valid_labels[idx], dtype=torch.float32)


# 用于 DataLoader 的批处理函数，将多个小图合并为一个大图
def collate_fn(batch):
    import dgl
    smiles, graphs, labels = map(list, zip(*batch))
    bg = dgl.batch(graphs)
    labels = torch.stack(labels)
    return smiles, bg, labels


# ==========================================
# 2. 数据处理与分层拆分 (Stratified Split)
# ==========================================
def prepare_data(csv_path):
    print("加载清洗后的数据...")
    df = pd.read_csv(csv_path)

    # 计算正负样本权重 (用于处理不平衡数据)
    num_neg = (df['Activity'] == 0).sum()
    num_pos = (df['Activity'] == 1).sum()
    pos_weight_val = num_neg / num_pos if num_pos > 0 else 1.0
    print(f"数据分布 -> Inactive: {num_neg}, Active: {num_pos}")
    print(f"计算出的正样本权重 (pos_weight): {pos_weight_val:.2f}")

    dataset = RORytDataset(df)

    # 执行分层随机拆分 (Stratified Random Split)
    print("执行分层随机拆分以保证正样本均匀分布...")
    indices = list(range(len(dataset)))
    labels = df['Activity'].tolist()

    # 第一次拆分：80% 训练集，20% 临时集（包含验证和测试）
    train_idx, temp_idx, _, temp_labels = train_test_split(
        indices, labels, test_size=0.2, stratify=labels, random_state=42
    )

    # 第二次拆分：将 20% 的临时集平分为验证集(10%)和测试集(10%)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=temp_labels, random_state=42
    )

    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    test_set = Subset(dataset, test_idx)

    train_loader = DataLoader(train_set, batch_size=128, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=128, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader, dataset, pos_weight_val


# ==========================================
# 3. 模型训练与评估闭环 (Training & Evaluation)
# ==========================================
def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for _, bg, labels in dataloader:
        bg = bg.to(device)
        labels = labels.to(device).unsqueeze(1)

        # 提取节点和边特征
        node_feats = bg.ndata['h']
        edge_feats = bg.edata['e']

        # 前向传播
        logits = model(bg, node_feats, edge_feats)
        loss = criterion(logits, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for _, bg, labels in dataloader:
            bg = bg.to(device)
            node_feats = bg.ndata['h']
            edge_feats = bg.edata['e']

            logits = model(bg, node_feats, edge_feats)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_preds.extend(probs)
            all_labels.extend(labels.numpy())

    # 计算 ROC-AUC 和 PR-AUC
    try:
        roc_auc = roc_auc_score(all_labels, all_preds)
    except ValueError:
        roc_auc = 0.0

    try:
        pr_auc = average_precision_score(all_labels, all_preds)
    except ValueError:
        pr_auc = 0.0

    return roc_auc, pr_auc


# ==========================================
# 主程序 (Main Pipeline)
# ==========================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用计算设备: {device}")

    # 1. 准备数据 (务必确认目录下有这清洗好的文件)
    csv_file = 'F:\Python\活性筛选\cleaned_AID_2557_dataset.csv'
    train_loader, val_loader, test_loader, base_dataset, pos_weight_val = prepare_data(csv_file)

    # 2. 实例化 AttentiveFP 模型
    node_feat_size = base_dataset.node_featurizer.feat_size()
    edge_feat_size = base_dataset.edge_featurizer.feat_size()

    model = AttentiveFPPredictor(node_feat_size=node_feat_size,
                                 edge_feat_size=edge_feat_size,
                                 num_layers=2,
                                 num_timesteps=2,
                                 graph_feat_size=200,
                                 n_tasks=1).to(device)

    # 3. 定义损失函数与优化器
    # 引入类别权重，解决极度不平衡问题
    weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

    # 4. 训练循环
    epochs = 50
    # 设为 -1.0，确保第一轮无论如何都会保存一次基础模型，避免 FileNotFoundError
    best_val_pr_auc = -1.0

    print("\n开始训练...")
    for epoch in range(epochs):
        loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_roc_auc, val_pr_auc = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | Loss: {loss:.4f} | Val ROC-AUC: {val_roc_auc:.4f} | Val PR-AUC: {val_pr_auc:.4f}")

        # 保存表现最好的模型 (基于 PR-AUC)
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            torch.save(model.state_dict(), 'best_attentivefp_model_2557.pth')
            print(f"  -> 发现更好的模型！已保存。")

    # 5. 期末考试：在测试集上评估
    print("\n加载最佳模型进行最终测试...")
    model.load_state_dict(torch.load('best_attentivefp_model_2557.pth'))
    test_roc_auc, test_pr_auc = evaluate(model, test_loader, device)

    print(f"训练完成！")
    print(f"测试集 (Test Set) 最终 ROC-AUC: {test_roc_auc:.4f}")
    print(f"测试集 (Test Set) 最终 PR-AUC: {test_pr_auc:.4f}")
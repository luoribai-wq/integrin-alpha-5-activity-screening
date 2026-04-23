import pandas as pd
import torch
import dgl
from dgllife.utils import smiles_to_bigraph, CanonicalAtomFeaturizer, CanonicalBondFeaturizer
from dgllife.model import AttentiveFPPredictor
from rdkit import Chem


# ==========================================
# 1. 基础配置与模型加载
# ==========================================
def load_trained_model(model_path, device):
    print("正在加载模型结构与权重...")
    # 必须要和训练时的特征提取器保持绝对一致
    node_featurizer = CanonicalAtomFeaturizer()
    edge_featurizer = CanonicalBondFeaturizer()

    # 实例化一个空的模型框架
    model = AttentiveFPPredictor(
        node_feat_size=node_featurizer.feat_size(),
        edge_feat_size=edge_featurizer.feat_size(),
        num_layers=2,
        num_timesteps=2,
        graph_feat_size=200,
        n_tasks=1
    ).to(device)

    # 加载 .pth 权重文件 (map_location 确保在没 GPU 的机器上也能读 GPU 训练的模型)
    model.load_state_dict(torch.load(model_path, map_location=device))

    # 极其重要：将模型设置为评估模式！关闭 Dropout 等训练专属机制
    model.eval()
    print("模型加载完毕！")
    return model, node_featurizer, edge_featurizer


# ==========================================
# 2. 预测单批次数据
# ==========================================
def predict_smiles_list(smiles_list, model, node_featurizer, edge_featurizer, device):
    valid_smiles = []
    graphs = []

    # 将文本 SMILES 转换为 DGL 图
    for sml in smiles_list:
        # RDKit 隐式校验 SMILES 是否合法
        mol = Chem.MolFromSmiles(sml)
        if mol is None:
            continue

        g = smiles_to_bigraph(sml,
                              node_featurizer=node_featurizer,
                              edge_featurizer=edge_featurizer)
        if g is not None:
            graphs.append(g)
            valid_smiles.append(sml)

    if not graphs:
        return [], []

    # 批处理图并放入计算设备
    bg = dgl.batch(graphs).to(device)
    node_feats = bg.ndata['h']
    edge_feats = bg.edata['e']

    # 关闭梯度计算，节省显存并加速
    with torch.no_grad():
        logits = model(bg, node_feats, edge_feats)
        # 将原始输出 (Logits) 压缩到 0 ~ 1 的概率空间
        probs = torch.sigmoid(logits).cpu().numpy().flatten()

    return valid_smiles, probs


# ==========================================
# 3. 主程序：读取文件 -> 预测 -> 筛选输出
# ==========================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 你的模型路径和需要预测的新数据路径
    MODEL_PATH = 'best_attentivefp_model_2557.pth'
    INPUT_CSV = 'F:\Python\活性筛选\Done.csv'  # 你的未知天然产物库 (需要有 SMILES 列)
    OUTPUT_CSV = 'predicted_hits_2557.csv'  # 预测结果保存路径

    # 我们设定一个阈值，预测概率 > 0.8 的才被认为是潜在的 Hit
    THRESHOLD = 0.8

    # 2. 加载模型
    model, node_feat, edge_feat = load_trained_model(MODEL_PATH, device)

    # 3. 读取待筛选的分子库
    print(f"读取待筛选数据: {INPUT_CSV}")
    try:
        df = pd.read_csv(INPUT_CSV)
        smiles_data = df['SMILES'].dropna().tolist()
    except Exception as e:
        print(f"读取数据失败: {e}")
        # 这里给几个测试分子作为兜底演示，包括著名的原小檗碱类化合物
        smiles_data = [
            'C1=CC=C(C=C1)C2=CC=CC=C2',  # 苯（瞎写的，应该没活性）
            'COC1=C(C2=C(C=C1)C[N+]3=C(C2)C=C4C(=C3C)C=C(C(=C4)OC)OC)O',  # 黄连素相关骨架
            'C1=CC2=C(C=C1)C=C3C(=C2)C=CC4=CC=CC=C43'  # 随便写个稠环
        ]
        print("已切换为演示模式，使用内置分子进行测试。")

    # 4. 执行预测
    print(f"开始对 {len(smiles_data)} 个分子进行预测...")
    valid_smiles, probabilities = predict_smiles_list(smiles_data, model, node_feat, edge_feat, device)

    # 5. 整理结果并过滤
    results_df = pd.DataFrame({
        'SMILES': valid_smiles,
        'Probability': probabilities
    })

    # 按照概率从高到低排序
    results_df = results_df.sort_values(by='Probability', ascending=False)

    # 过滤出高分命中物 (Hits)
    hits_df = results_df[results_df['Probability'] >= THRESHOLD]

    print(f"\n筛选完成！发现 {len(hits_df)} 个预测概率 >= {THRESHOLD} 的潜在高活性分子：")
    print(hits_df.head(10))  # 打印前十个看看

    # 6. 保存结果
    results_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n所有预测结果已保存至: {OUTPUT_CSV}")
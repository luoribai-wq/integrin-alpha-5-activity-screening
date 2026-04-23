import pandas as pd
from rdkit import Chem

# 1. 加载数据
df = pd.read_csv('AID_2557_datatable.csv', low_memory=False)

# 2. 去除PubChem文件特有的前3行元数据 (SMILES为空的行)
df_clean = df.dropna(subset=['PUBCHEM_EXT_DATASOURCE_SMILES'])

# 3. 过滤活性标签：剔除 Inconclusive (不确定) 和 Unspecified (未指定) 的数据
# 只保留 Active 和 Inactive
df_clean = df_clean[df_clean['PUBCHEM_ACTIVITY_OUTCOME'].isin(['Active', 'Inactive'])]

# 4. 标签二值化：Active 映射为 1，Inactive 映射为 0
df_clean['Activity'] = df_clean['PUBCHEM_ACTIVITY_OUTCOME'].map({'Active': 1, 'Inactive': 0})

# 5. 重命名 SMILES 列并提取我们需要的列
df_clean = df_clean.rename(columns={'PUBCHEM_EXT_DATASOURCE_SMILES': 'SMILES'})
final_df = df_clean[['SMILES', 'Activity']].copy()

# ==========================================
# 进阶操作：利用 RDKit 清洗 SMILES 并去重
# ==========================================
def standardize_smiles(smiles):
    try:
        # RDKit 读取并转换为标准的 Canonical SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            return Chem.MolToSmiles(mol)
        else:
            return None
    except:
        return None

print("正在使用 RDKit 标准化 SMILES 结构，请稍候...")
final_df['SMILES'] = final_df['SMILES'].apply(standardize_smiles)

# 删除无法被 RDKit 识别的无效分子
final_df = final_df.dropna(subset=['SMILES'])

# 处理重复分子：如果同一个SMILES出现多次（比如既有Active又有Inactive），直接保守丢弃冲突项
final_df = final_df.drop_duplicates(subset=['SMILES'], keep='first')

# 6. 保存为可以直接喂给模型的纯净 CSV
output_filename = "cleaned_AID_2557_dataset.csv"
final_df.to_csv(output_filename, index=False)

print(f"清洗完成！数据已保存为 {output_filename}")
print(final_df['Activity'].value_counts())
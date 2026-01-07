"""
天池新闻文本分类 - GPU训练脚本
使用 PyTorch TextCNN 方案
适用于魔搭社区GPU环境 (CUDA 12.4 + PyTorch 2.9)
包含 tqdm 进度条显示
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from tqdm import tqdm
import os
import time
from datetime import timedelta
from collections import Counter

# ============== 配置 ==============
DATA_DIR = '.'
MODEL_DIR = './models'
N_FOLDS = 5
RANDOM_STATE = 42

# 模型参数
MAX_LEN = 3000          # 最大序列长度
VOCAB_SIZE = 8000       # 词汇表大小
EMBED_DIM = 256         # 嵌入维度
NUM_FILTERS = 256       # 卷积核数量
FILTER_SIZES = [2, 3, 4, 5]  # 卷积核大小
DROPOUT = 0.5
NUM_CLASSES = 14

# 训练参数
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 1e-3
PATIENCE = 3            # 早停耐心值

# 设备
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 标签映射
LABEL_MAP = {
    0: '科技', 1: '股票', 2: '体育', 3: '娱乐', 4: '时政',
    5: '社会', 6: '教育', 7: '财经', 8: '家居', 9: '游戏',
    10: '房产', 11: '时尚', 12: '彩票', 13: '星座'
}

def format_time(seconds):
    """格式化时间显示"""
    if seconds < 60:
        return f"{seconds:.1f}秒"
    elif seconds < 3600:
        return f"{seconds/60:.1f}分钟"
    else:
        return f"{seconds/3600:.1f}小时"

# ============== 数据集类 ==============
class TextDataset(Dataset):
    def __init__(self, texts, labels=None, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # 将文本转换为整数序列
        text = self.texts[idx]
        tokens = [int(x) for x in text.split()[:self.max_len]]
        
        # 填充或截断
        if len(tokens) < self.max_len:
            tokens = tokens + [0] * (self.max_len - len(tokens))
        
        tokens = torch.tensor(tokens, dtype=torch.long)
        
        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return tokens, label
        return tokens

# ============== TextCNN 模型 ==============
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_filters, filter_sizes, num_classes, dropout=0.5):
        super(TextCNN, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # 多个不同大小的卷积层
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)
    
    def forward(self, x):
        # x: (batch_size, seq_len)
        x = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        x = x.permute(0, 2, 1)  # (batch_size, embed_dim, seq_len)
        
        # 多卷积核卷积 + 最大池化
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x))  # (batch_size, num_filters, seq_len - fs + 1)
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)  # (batch_size, num_filters)
            conv_outputs.append(pooled)
        
        # 拼接所有卷积输出
        x = torch.cat(conv_outputs, dim=1)  # (batch_size, num_filters * len(filter_sizes))
        x = self.dropout(x)
        x = self.fc(x)
        
        return x

# ============== 训练函数 (带进度条) ==============
def train_epoch(model, dataloader, criterion, optimizer, device, epoch, total_epochs):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    # 创建进度条
    pbar = tqdm(dataloader, 
                desc=f'Training', 
                leave=False,
                bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}, loss={postfix}]')
    
    running_loss = 0
    for batch_idx, (texts, labels) in enumerate(pbar):
        texts, labels = texts.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        running_loss = total_loss / (batch_idx + 1)
        
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # 更新进度条
        current_f1 = f1_score(all_labels, all_preds, average='macro') if len(all_labels) > 100 else 0
        pbar.set_postfix_str(f'{running_loss:.4f}, f1={current_f1:.4f}')
    
    avg_loss = total_loss / len(dataloader)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return avg_loss, f1

def evaluate(model, dataloader, criterion, device, desc='Validating'):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    # 创建进度条
    pbar = tqdm(dataloader, 
                desc=desc, 
                leave=False,
                bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
    
    with torch.no_grad():
        for texts, labels in pbar:
            texts, labels = texts.to(device), labels.to(device)
            
            outputs = model(texts)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return avg_loss, f1, np.array(all_preds)

def predict(model, dataloader, device):
    model.eval()
    all_preds = []
    all_probs = []
    
    # 创建进度条
    pbar = tqdm(dataloader, 
                desc='Predicting', 
                leave=False,
                bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
    
    with torch.no_grad():
        for texts in pbar:
            if isinstance(texts, tuple):
                texts = texts[0]
            texts = texts.to(device)
            
            outputs = model(texts)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_probs)

# ============== 主函数 ==============
def main():
    program_start = time.time()
    
    print("\n" + "=" * 60)
    print("🚀 天池新闻文本分类 - PyTorch TextCNN (GPU)")
    print("=" * 60)
    print(f"   设备: {DEVICE}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"   预计总耗时: 15-30分钟")
    print("=" * 60)
    
    # 设置随机种子
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)
    
    # ===== 加载数据 =====
    print("\n📁 正在加载数据...")
    start_time = time.time()
    
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train_set.csv'), sep='\t')
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'test_a.csv'), sep='\t')
    
    print(f"✅ 数据加载完成! 耗时: {format_time(time.time() - start_time)}")
    print(f"   训练集: {len(train_df):,} 条 | 测试集: {len(test_df):,} 条")
    
    texts = train_df['text'].values
    labels = train_df['label'].values
    test_texts = test_df['text'].values
    
    # ===== K折交叉验证 =====
    print(f"\n🔄 开始 {N_FOLDS} 折交叉验证训练...")
    print(f"   每折预计耗时: 3-5分钟")
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    oof_preds = np.zeros((len(texts), NUM_CLASSES))
    test_preds = np.zeros((len(test_texts), NUM_CLASSES))
    fold_scores = []
    fold_times = []
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    for fold, (train_idx, valid_idx) in enumerate(skf.split(texts, labels)):
        fold_start = time.time()
        
        print(f"\n{'─' * 60}")
        print(f"📊 Fold {fold + 1}/{N_FOLDS}")
        print('─' * 60)
        
        if fold_times:
            eta = np.mean(fold_times) * (N_FOLDS - fold)
            print(f"   预计剩余时间: {format_time(eta)}")
        
        # 准备数据
        train_texts, valid_texts = texts[train_idx], texts[valid_idx]
        train_labels, valid_labels = labels[train_idx], labels[valid_idx]
        
        train_dataset = TextDataset(train_texts, train_labels)
        valid_dataset = TextDataset(valid_texts, valid_labels)
        test_dataset = TextDataset(test_texts)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
        valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        
        print(f"   训练批次: {len(train_loader)} | 验证批次: {len(valid_loader)}")
        
        # 创建模型
        model = TextCNN(
            vocab_size=VOCAB_SIZE,
            embed_dim=EMBED_DIM,
            num_filters=NUM_FILTERS,
            filter_sizes=FILTER_SIZES,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT
        ).to(DEVICE)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        
        # 训练
        best_f1 = 0
        patience_counter = 0
        
        for epoch in range(EPOCHS):
            print(f"\n   Epoch {epoch+1}/{EPOCHS}")
            
            train_loss, train_f1 = train_epoch(model, train_loader, criterion, optimizer, DEVICE, epoch, EPOCHS)
            valid_loss, valid_f1, _ = evaluate(model, valid_loader, criterion, DEVICE)
            scheduler.step()
            
            # 显示结果
            status = ""
            if valid_f1 > best_f1:
                best_f1 = valid_f1
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(MODEL_DIR, f'textcnn_fold{fold+1}.pth'))
                status = " ⭐ Best!"
            else:
                patience_counter += 1
            
            print(f"   └─ Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f}")
            print(f"   └─ Valid Loss: {valid_loss:.4f} | Valid F1: {valid_f1:.4f}{status}")
            
            if patience_counter >= PATIENCE:
                print(f"   └─ 早停! 验证F1连续{PATIENCE}轮未提升")
                break
        
        # 加载最佳模型进行预测
        model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'textcnn_fold{fold+1}.pth'), weights_only=True))
        
        # 验证集预测
        _, _, valid_preds_labels = evaluate(model, valid_loader, criterion, DEVICE)
        valid_f1 = f1_score(valid_labels, valid_preds_labels, average='macro')
        
        # 获取概率预测
        print("\n   获取验证集预测概率...")
        model.eval()
        with torch.no_grad():
            valid_probs = []
            for batch_texts, _ in tqdm(valid_loader, desc='   OOF Pred', leave=False):
                batch_texts = batch_texts.to(DEVICE)
                outputs = model(batch_texts)
                probs = F.softmax(outputs, dim=1)
                valid_probs.extend(probs.cpu().numpy())
            oof_preds[valid_idx] = np.array(valid_probs)
        
        # 测试集预测
        print("   获取测试集预测概率...")
        _, test_probs = predict(model, test_loader, DEVICE)
        test_preds += test_probs / N_FOLDS
        
        fold_time = time.time() - fold_start
        fold_times.append(fold_time)
        fold_scores.append(best_f1)
        
        print(f"\n   ✅ Fold {fold+1} 完成!")
        print(f"   └─ Best F1: {best_f1:.4f}")
        print(f"   └─ 耗时: {format_time(fold_time)}")
    
    # ===== 汇总结果 =====
    oof_labels = np.argmax(oof_preds, axis=1)
    overall_f1 = f1_score(labels, oof_labels, average='macro')
    
    print(f"\n{'=' * 60}")
    print("🎉 交叉验证完成!")
    print(f"{'=' * 60}")
    print(f"   各折 F1: {[f'{s:.4f}' for s in fold_scores]}")
    print(f"   平均 F1: {np.mean(fold_scores):.4f} (+/- {np.std(fold_scores):.4f})")
    print(f"   OOF F1:  {overall_f1:.4f}")
    
    # 保存预测概率
    np.save(os.path.join(MODEL_DIR, 'test_probs_gpu.npy'), test_preds)
    np.save(os.path.join(MODEL_DIR, 'oof_probs_gpu.npy'), oof_preds)
    
    # ===== 生成提交文件 =====
    print("\n📝 生成提交文件...")
    test_labels = np.argmax(test_preds, axis=1)
    submit_df = pd.DataFrame({'label': test_labels})
    submit_df.to_csv('submit.csv', index=False)
    
    print(f"✅ 提交文件已生成: submit.csv")
    print(f"   预测分布:")
    for label, count in pd.Series(test_labels).value_counts().sort_index().items():
        print(f"      {label} ({LABEL_MAP[label]}): {count:,}")
    
    total_time = time.time() - program_start
    print(f"\n{'=' * 60}")
    print(f"🎊 全部完成! 总耗时: {format_time(total_time)}")
    print(f"   请将 submit.csv 提交到天池平台")
    print(f"{'=' * 60}\n")

if __name__ == '__main__':
    main()

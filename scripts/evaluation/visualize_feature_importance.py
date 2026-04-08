#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
特征重要性对比可视化脚本

读取所有模型的特征重要性，生成对比图像。
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from loguru import logger

from src.utils.logger import setup_logger

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# 模型配置
MODELS = {
    "统一模型 (LightGBM)": {
        "path": "outputs/metrics/load/unified_lgbm_feature_importance.csv",
        "color": "#1f77b4",
    },
    "市场独立模型 (LightGBM)": {
        "path": "outputs/metrics/load/market_only_lgbm_feature_importance.csv",
        "color": "#ff7f0e",
    },
    "市场独立模型 (XGBoost)": {
        "path": "outputs/metrics/load/market_only_xgboost_feature_importance.csv",
        "color": "#2ca02c",
    },
    "企业独立模型 (LightGBM)": {
        "path": "outputs/metrics/load/company_only_lgbm_feature_importance.csv",
        "color": "#d62728",
    },
    "企业独立模型 (XGBoost)": {
        "path": "outputs/metrics/load/company_only_xgboost_feature_importance.csv",
        "color": "#9467bd",
    },
}


def load_feature_importance(model_name: str, file_path: str) -> pd.DataFrame:
    """加载特征重要性数据"""
    path = project_root / file_path
    if not path.exists():
        logger.warning(f"文件不存在: {path}")
        return None
    
    df = pd.read_csv(path)
    df["model"] = model_name
    return df


def normalize_importance(df: pd.DataFrame) -> pd.DataFrame:
    """归一化特征重要性到0-100"""
    df = df.copy()
    df["importance_normalized"] = (df["importance"] / df["importance"].max()) * 100
    return df


def plot_top_features_comparison(df_all: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """绘制所有模型的前N个重要特征对比"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'各模型 Top {top_n} 特征重要性对比', fontsize=16, fontweight='bold')
    
    models = df_all["model"].unique()
    
    for idx, model in enumerate(models):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        df_model = df_all[df_all["model"] == model].copy()
        df_model = df_model.sort_values("importance", ascending=False).head(top_n)
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(df_model)))
        bars = ax.barh(range(len(df_model)), df_model["importance"], color=colors)
        
        ax.set_yticks(range(len(df_model)))
        ax.set_yticklabels(df_model["feature"], fontsize=9)
        ax.set_xlabel('重要性', fontsize=10)
        ax.set_title(model, fontsize=11, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()
        
        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, df_model["importance"])):
            ax.text(val * 0.01, i, f'{val:.0f}', va='center', fontsize=8)
    
    # 隐藏多余的子图
    for idx in range(len(models), 6):
        row = idx // 3
        col = idx % 3
        axes[row, col].axis('off')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"图像已保存: {save_path}")
    return fig


def plot_heatmap_comparison(df_all: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """绘制特征重要性热力图对比"""
    # 获取所有模型的前N个特征
    all_top_features = set()
    for model in df_all["model"].unique():
        df_model = df_all[df_all["model"] == model].copy()
        top_features = df_model.nlargest(top_n, "importance")["feature"].tolist()
        all_top_features.update(top_features)
    
    all_top_features = sorted(list(all_top_features))
    
    # 构建热力图数据
    heatmap_data = []
    models = df_all["model"].unique()
    
    for model in models:
        df_model = df_all[df_all["model"] == model].copy()
        row = []
        for feature in all_top_features:
            feat_data = df_model[df_model["feature"] == feature]
            if len(feat_data) > 0:
                # 归一化到0-1
                max_imp = df_model["importance"].max()
                normalized = feat_data["importance"].iloc[0] / max_imp if max_imp > 0 else 0
                row.append(normalized)
            else:
                row.append(0)
        heatmap_data.append(row)
    
    heatmap_df = pd.DataFrame(heatmap_data, index=models, columns=all_top_features)
    
    # 绘制热力图
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(heatmap_df.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    
    ax.set_xticks(range(len(all_top_features)))
    ax.set_xticklabels(all_top_features, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('归一化重要性', fontsize=10)
    
    ax.set_title('各模型特征重要性热力图对比 (Top Features)', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"热力图已保存: {save_path}")
    return fig


def plot_side_by_side_comparison(df_all: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """绘制并排对比图（按模型类型分组）"""
    models = df_all["model"].unique()
    
    # 获取所有模型共有的前N个特征
    feature_counts = df_all.groupby("feature")["importance"].max().sort_values(ascending=False)
    common_features = feature_counts.head(top_n).index.tolist()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # 市场模型对比
    market_models = [m for m in models if "市场" in m]
    if market_models:
        ax1 = axes[0]
        x = np.arange(len(common_features))
        width = 0.35
        
        for idx, model in enumerate(market_models):
            df_model = df_all[df_all["model"] == model].copy()
            importances = []
            for feat in common_features:
                feat_data = df_model[df_model["feature"] == feat]
                if len(feat_data) > 0:
                    # 归一化
                    max_imp = df_model["importance"].max()
                    normalized = feat_data["importance"].iloc[0] / max_imp if max_imp > 0 else 0
                    importances.append(normalized)
                else:
                    importances.append(0)
            
            offset = (idx - len(market_models)/2 + 0.5) * width
            ax1.bar(x + offset, importances, width, label=model, alpha=0.8)
        
        ax1.set_xlabel('特征', fontsize=11)
        ax1.set_ylabel('归一化重要性', fontsize=11)
        ax1.set_title('市场模型特征重要性对比', fontsize=12, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(common_features, rotation=45, ha='right', fontsize=9)
        ax1.legend(fontsize=9)
        ax1.grid(axis='y', alpha=0.3)
    
    # 企业模型对比
    company_models = [m for m in models if "企业" in m]
    if company_models:
        ax2 = axes[1]
        x = np.arange(len(common_features))
        width = 0.35
        
        for idx, model in enumerate(company_models):
            df_model = df_all[df_all["model"] == model].copy()
            importances = []
            for feat in common_features:
                feat_data = df_model[df_model["feature"] == feat]
                if len(feat_data) > 0:
                    # 归一化
                    max_imp = df_model["importance"].max()
                    normalized = feat_data["importance"].iloc[0] / max_imp if max_imp > 0 else 0
                    importances.append(normalized)
                else:
                    importances.append(0)
            
            offset = (idx - len(company_models)/2 + 0.5) * width
            ax2.bar(x + offset, importances, width, label=model, alpha=0.8)
        
        ax2.set_xlabel('特征', fontsize=11)
        ax2.set_ylabel('归一化重要性', fontsize=11)
        ax2.set_title('企业模型特征重要性对比', fontsize=12, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(common_features, rotation=45, ha='right', fontsize=9)
        ax2.legend(fontsize=9)
        ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"并排对比图已保存: {save_path}")
    return fig


def plot_unified_vs_independent(df_all: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """绘制统一模型 vs 独立模型对比"""
    unified_model = "统一模型 (LightGBM)"
    market_model = "市场独立模型 (LightGBM)"
    company_model = "企业独立模型 (LightGBM)"
    
    # 获取特征
    df_unified = df_all[df_all["model"] == unified_model].copy()
    df_market = df_all[df_all["model"] == market_model].copy()
    df_company = df_all[df_all["model"] == company_model].copy()
    
    # 获取所有模型共有的前N个特征
    all_features = set()
    for df in [df_unified, df_market, df_company]:
        if len(df) > 0:
            top_features = df.nlargest(top_n, "importance")["feature"].tolist()
            all_features.update(top_features)
    
    common_features = sorted(list(all_features))[:top_n]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 市场对比
    ax1 = axes[0]
    if len(df_unified) > 0 and len(df_market) > 0:
        unified_imp = []
        market_imp = []
        
        for feat in common_features:
            # 统一模型（市场部分）
            feat_data = df_unified[df_unified["feature"] == feat]
            if len(feat_data) > 0:
                max_imp = df_unified["importance"].max()
                unified_imp.append(feat_data["importance"].iloc[0] / max_imp if max_imp > 0 else 0)
            else:
                unified_imp.append(0)
            
            # 市场独立模型
            feat_data = df_market[df_market["feature"] == feat]
            if len(feat_data) > 0:
                max_imp = df_market["importance"].max()
                market_imp.append(feat_data["importance"].iloc[0] / max_imp if max_imp > 0 else 0)
            else:
                market_imp.append(0)
        
        x = np.arange(len(common_features))
        width = 0.35
        ax1.bar(x - width/2, unified_imp, width, label=unified_model, alpha=0.8)
        ax1.bar(x + width/2, market_imp, width, label=market_model, alpha=0.8)
        ax1.set_xlabel('特征', fontsize=11)
        ax1.set_ylabel('归一化重要性', fontsize=11)
        ax1.set_title('统一模型 vs 市场独立模型', fontsize=12, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(common_features, rotation=45, ha='right', fontsize=9)
        ax1.legend(fontsize=9)
        ax1.grid(axis='y', alpha=0.3)
    
    # 企业对比
    ax2 = axes[1]
    if len(df_unified) > 0 and len(df_company) > 0:
        unified_imp = []
        company_imp = []
        
        for feat in common_features:
            # 统一模型（企业部分）
            feat_data = df_unified[df_unified["feature"] == feat]
            if len(feat_data) > 0:
                max_imp = df_unified["importance"].max()
                unified_imp.append(feat_data["importance"].iloc[0] / max_imp if max_imp > 0 else 0)
            else:
                unified_imp.append(0)
            
            # 企业独立模型
            feat_data = df_company[df_company["feature"] == feat]
            if len(feat_data) > 0:
                max_imp = df_company["importance"].max()
                company_imp.append(feat_data["importance"].iloc[0] / max_imp if max_imp > 0 else 0)
            else:
                company_imp.append(0)
        
        x = np.arange(len(common_features))
        width = 0.35
        ax2.bar(x - width/2, unified_imp, width, label=unified_model, alpha=0.8)
        ax2.bar(x + width/2, company_imp, width, label=company_model, alpha=0.8)
        ax2.set_xlabel('特征', fontsize=11)
        ax2.set_ylabel('归一化重要性', fontsize=11)
        ax2.set_title('统一模型 vs 企业独立模型', fontsize=12, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(common_features, rotation=45, ha='right', fontsize=9)
        ax2.legend(fontsize=9)
        ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"统一vs独立对比图已保存: {save_path}")
    return fig


def main():
    """主函数"""
    setup_logger()
    logger.info("=" * 60)
    logger.info("特征重要性对比可视化")
    logger.info("=" * 60)
    
    # 加载所有模型的特征重要性
    dfs = []
    for model_name, config in MODELS.items():
        df = load_feature_importance(model_name, config["path"])
        if df is not None:
            dfs.append(df)
            logger.info(f"已加载: {model_name} ({len(df)} 个特征)")
        else:
            logger.warning(f"跳过: {model_name} (文件不存在)")
    
    if not dfs:
        logger.error("没有找到任何特征重要性文件！")
        return
    
    df_all = pd.concat(dfs, ignore_index=True)
    logger.info(f"总共加载 {len(df_all)} 条特征重要性记录")
    
    # 创建输出目录
    output_dir = project_root / "outputs" / "visualizations" / "load"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成各种对比图
    logger.info("生成特征重要性对比图...")
    
    # 1. 各模型Top特征对比（子图）
    fig1 = plot_top_features_comparison(df_all, top_n=15)
    save_path1 = output_dir / "feature_importance_top15_comparison.png"
    fig1.savefig(save_path1, dpi=300, bbox_inches='tight')
    plt.close(fig1)
    logger.info(f"[OK] 已保存: {save_path1}")
    
    # 2. 热力图对比
    fig2 = plot_heatmap_comparison(df_all, top_n=20)
    save_path2 = output_dir / "feature_importance_heatmap.png"
    fig2.savefig(save_path2, dpi=300, bbox_inches='tight')
    plt.close(fig2)
    logger.info(f"[OK] 已保存: {save_path2}")
    
    # 3. 并排对比（市场 vs 企业）
    fig3 = plot_side_by_side_comparison(df_all, top_n=15)
    save_path3 = output_dir / "feature_importance_side_by_side.png"
    fig3.savefig(save_path3, dpi=300, bbox_inches='tight')
    plt.close(fig3)
    logger.info(f"[OK] 已保存: {save_path3}")
    
    # 4. 统一模型 vs 独立模型
    fig4 = plot_unified_vs_independent(df_all, top_n=15)
    save_path4 = output_dir / "feature_importance_unified_vs_independent.png"
    fig4.savefig(save_path4, dpi=300, bbox_inches='tight')
    plt.close(fig4)
    logger.info(f"[OK] 已保存: {save_path4}")
    
    # 保存汇总数据
    summary_path = output_dir / "feature_importance_summary.csv"
    df_summary = df_all.pivot_table(
        index="feature",
        columns="model",
        values="importance",
        aggfunc="first"
    )
    df_summary.to_csv(summary_path, encoding="utf-8-sig")
    logger.info(f"[OK] 汇总数据已保存: {summary_path}")
    
    logger.info("=" * 60)
    logger.info("特征重要性对比可视化完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

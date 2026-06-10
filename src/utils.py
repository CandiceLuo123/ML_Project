"""
工具函数模块
包含数据预处理、评估指标、可视化等功能
"""
import re
import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.model_selection import train_test_split


def clean_resume_text(text: str) -> str:
    """清洗简历文本：去除多余空白、特殊字符"""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\u4e00-\u9fff\w\s.,;:!?()（）【】《》""''、。，；：！？\-\+\d]', '', text)
    return text.strip()


def extract_sections(text: str) -> Dict[str, str]:
    """从简历文本中提取结构化段落"""
    sections = {}
    patterns = {
        'personal': r'(?:基本信息|个人信息|个人资料)[：:](.*?)(?=(?:教育|工作|项目|技能|证书|自我|$)|\Z)',
        'education': r'(?:教育背景|教育经历|学历)[：:](.*?)(?=(?:工作|项目|技能|证书|自我|$)|\Z)',
        'work': r'(?:工作经历|工作经验|实习经历)[：:](.*?)(?=(?:教育|项目|技能|证书|自我|$)|\Z)',
        'project': r'(?:项目经验|项目经历)[：:](.*?)(?=(?:教育|工作|技能|证书|自我|$)|\Z)',
        'skills': r'(?:技能|专业技能|技术栈)[：:](.*?)(?=(?:教育|工作|项目|证书|自我|$)|\Z)',
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.DOTALL)
        if match:
            sections[key] = match.group(1).strip()
    return sections


def parse_date_range(text: str) -> Optional[Tuple[str, str]]:
    """解析日期范围"""
    pattern = r'(\d{4}[./-]\d{1,2})\s*[-~至到]\s*(\d{4}[./-]\d{1,2}|至今|现在)'
    match = re.search(pattern, text)
    if match:
        return match.group(1), match.group(2)
    return None


def calculate_metrics(y_true: List[int], y_pred: List[int], labels: Optional[List[str]] = None) -> Dict:
    """计算分类评估指标"""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    accuracy = accuracy_score(y_true, y_pred)
    return {
        'accuracy': round(accuracy, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1_score': round(f1, 4),
    }


def split_dataset(data: List, labels: List, test_size: float = 0.2, random_state: int = 42):
    """划分训练集和测试集"""
    return train_test_split(data, labels, test_size=test_size, random_state=random_state, stratify=labels)


def save_json(data: Dict, filepath: str):
    """保存JSON文件"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(filepath: str) -> Dict:
    """加载JSON文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def normalize_scores(scores: List[float]) -> List[float]:
    """Min-Max归一化"""
    min_val, max_val = min(scores), max(scores)
    if max_val == min_val:
        return [0.5] * len(scores)
    return [(s - min_val) / (max_val - min_val) for s in scores]

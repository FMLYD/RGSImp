import gc

import torch.cuda
from model.RGSImp import *
from model.ot_imp import OTImputation
import sys
import warnings
import pandas as pd
import numpy as np
import os
import argparse
from hyperimpute.plugins.imputers import Imputers, ImputerPlugin
from utils.utils import RMSE, MAE,MSE
from hyperimpute.plugins.utils.simulate import simulate_nan
from hyperimpute.utils.optimizer import EarlyStoppingExceeded, create_study
import hyperimpute.plugins.core.params as params
from hyperimpute.plugins.imputers.plugin_EM import EMPlugin
from hyperimpute.plugins.imputers.plugin_gain import GainPlugin
from hyperimpute.plugins.imputers.plugin_ice import IterativeChainedEquationsPlugin
from hyperimpute.plugins.imputers.plugin_median import MedianPlugin
from hyperimpute.plugins.imputers.plugin_mean import MeanPlugin
from hyperimpute.plugins.imputers.plugin_mice import MicePlugin
from hyperimpute.plugins.imputers.plugin_miracle import MiraclePlugin
from hyperimpute.plugins.imputers.plugin_missforest import MissForestPlugin
from hyperimpute.plugins.imputers.plugin_miwae import MIWAEPlugin
from hyperimpute.plugins.imputers.plugin_softimpute import SoftImpute
from hyperimpute.plugins.imputers.plugin_most_frequent import MostFrequentPlugin
import ot
from utils.utils import enable_reproducible_results, kip_simulate_scenarios
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from model.ot_imp import *
from utils.model_others import KNNImputation, MissForestImputation
from dataloaders import dataset_loader
import torch
import yaml

# Define command-line argument parser
parser = argparse.ArgumentParser(description="Benchmark for Tabular Imputation")
parser.add_argument('--datasets', '-d', type=str, nargs='+', default=['mental-state','MEFAR_DOWN','pems03','mitbih','physiobank','faced'],
                    help='Names of the datasets to run (e.g. faced_graph pems03). Default: faced_graph')
parser.add_argument('--p', '-p', type=float, nargs='+', default=[0.1,0.3,0.5,0.7],
                    help='Missing probability values. Default: 0.1')
parser.add_argument('--data_dir', type=str, default="./masked_datasets",
                    help='Directory where datasets are located. Default: ./masked_datasets')
parser.add_argument('--output', '-o', type=str, default="./results.yaml",
                    help='Output YAML file to save results. Default: ./results.yaml')

args = parser.parse_args()

torch.set_default_tensor_type('torch.FloatTensor')

def load_data(file_path="./masked_datasets/faced_graph_masked.npz"):
    """加载指定路径的NPZ文件，处理边索引格式的邻接数据"""
    try:
        data = np.load(file_path)
        required_keys = ['A', 'X_original', 'X_masked', 'mask']
        missing_keys = [key for key in required_keys if key not in data]
        
        if missing_keys:
            raise ValueError(f"NPZ文件缺少必要的键: {missing_keys}")
        
        # 提取数据
        result = {
            'A': data['A'],           # 边索引，形状为[2, 边数]
            'X_original': data['X_original'],
            'X_masked': data['X_masked'],
            'mask': data['mask']
        }
        
        # 数据验证
        num_nodes = result['X_original'].shape[0]
        
        # 验证边索引格式
        if len(result['A'].shape) != 2 or result['A'].shape[0] != 2:
            raise ValueError(f"边索引形状错误: 预期 (2, 边数), 实际 {result['A'].shape}")
        
        # 验证节点索引是否在有效范围内
        max_node_idx = int(np.max(result['A']))
        if max_node_idx >= num_nodes:
            raise ValueError(f"边索引中包含无效节点 {max_node_idx}, 节点总数为 {num_nodes}")
        
        # 检查掩码形状是否正确
        if result['mask'].shape != result['X_original'].shape:
            raise ValueError(f"掩码形状错误: 预期 {result['X_original'].shape}, 实际 {result['mask'].shape}")
        
        # 检查是否有NaN值
        
        
        return result
    
    except FileNotFoundError:
        raise FileNotFoundError(f"文件未找到: {file_path}")
    except Exception as e:
        raise Exception(f"加载数据时发生错误: {str(e)}")
def edge_index_to_adj(edge_index, num_nodes, edge_weight=None, undirected=True):
    """
    Convert PyG edge_index [2, E] (torch or numpy) to adjacency numpy array (num_nodes x num_nodes).
    Accumulates duplicate edges. If undirected, symmetrize.
    """
    # to torch
    if isinstance(edge_index, np.ndarray):
        edge_index = torch.from_numpy(edge_index).long()
    edge_index = edge_index.long().to(DEVICE)
    E = edge_index.size(1)

    if edge_weight is None:
        edge_weight = torch.ones(E, dtype=torch.float, device=DEVICE)
    else:
        if isinstance(edge_weight, np.ndarray):
            edge_weight = torch.from_numpy(edge_weight).float()
        edge_weight = edge_weight.to(DEVICE).float()

    A = torch.zeros((num_nodes, num_nodes), dtype=torch.float, device=DEVICE)
    src, dst = edge_index[0], edge_index[1]
    A.index_put_((src, dst), edge_weight, accumulate=True)

    if undirected:
        A.index_put_((dst, src), edge_weight, accumulate=True)

    return A.cpu().numpy()
def add_self_loops_to_adj(edge_index, num_nodes, edge_weight=None, undirected=True):
    """
    在 edge_index 上添加自环并转为邻接矩阵
    """
    # 添加自环
    
    self_loops = torch.arange(num_nodes, dtype=torch.long).view(1, -1).repeat(2, 1)
    edge_index = torch.cat([torch.tensor(edge_index), self_loops], dim=1)

    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), dtype=torch.float)
    else:
        edge_weight = torch.cat([edge_weight, torch.ones(num_nodes, dtype=torch.float)], dim=0)

    # 转成邻接矩阵
    A = edge_index_to_adj(edge_index, num_nodes, edge_weight=edge_weight, undirected=undirected)
    return A

def calculate_metrics(original, imputed, mask):
    """计算被掩码区域的MSE和MAE"""
    original_masked = original[mask]
    imputed_masked = imputed[mask]
    
    mse = mean_squared_error(original_masked, imputed_masked)
    mae = mean_absolute_error(original_masked, imputed_masked)
    
    return {
        'mse': mse,
        'mae': mae
    }

def save_results_to_yaml(results, dataset_name, model_name, p_value=0.1):
    """
    将结果保存到YAML文件中，路径格式为 ./performance/{dataset}/{model}_{p}.yaml
    """
    # 创建目录
    performance_dir = "./performance"
    dataset_dir = os.path.join(performance_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    # 构造文件路径
    file_name = f"{model_name}_{p_value}.yaml"
    file_path = os.path.join(dataset_dir, file_name)
    
    # 保存结果到YAML文件
    with open(file_path, 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    print(f"结果已保存到: {file_path}")

def safe_wasserstein_distance(x_impute, x, mask, sample_size=500):
    """
    计算Wasserstein距离，使用样本点来避免计算复杂度过高
    """
    M = mask.sum(1) > 0
    nimp = M.sum().item()
    if nimp > sample_size:
        indices = np.random.choice(np.where(M)[0], sample_size, replace=False)
    else:
        indices = np.where(M)[0]
    dists = ((x_impute[indices][:, None] - x[indices]) ** 2).sum(2) / 2.
    wass = ot.emd2(np.ones(len(indices)) / len(indices), np.ones(len(indices)) / len(indices), dists)
    return wass

def run_experiment(dataset_name, p_value, data_dir="./masked_datasets"):
    """运行单个实验"""
    file_path = os.path.join(data_dir, f"{dataset_name}_{p_value}.npz")
    if not os.path.exists(file_path):
        file_path = os.path.join(data_dir, f"{dataset_name}.npz")
        
    print(f"加载数据: {file_path}")
    dataset = load_data(file_path)
    print("预处理数据...")
    edge_index_np = dataset['A']
    x = dataset['X_original']
    x_miss = dataset['X_masked']
    mask = dataset['mask']
    num_nodes = x.shape[0]
    edge_index = add_self_loops_to_adj(edge_index_np, num_nodes)

    models = {
         
              'RGSImp': RGSImp(batch_size=1024, lr=0.01, n_epochs=500, n_pairs=5, noise=0, numItermax=1000,
                                   stopThr=1e-3, normalize=1),
        }

    print(f"节点数量: {num_nodes}, 边数量: {edge_index_np.shape[1]}")
    # model_names=['mice','missforest','sink','tdm']
    model_names=['RGSImp']
    results = {}
    for model_name in model_names:
        model = models[model_name]

        if model_name not in ['mean', 'median', 'mostfrequent', 'gain', 'em', 'mice', 'miracle', 'ice', 'mice',
                                            'miwae','RGSImp']:
            x_impute = model.fit_transform(x_miss.copy())
        elif model_name in ['RGSImp']:
            x_impute = model.fit_transform(x_miss.copy(),edge_index_np)
        else:
            model._fit(x_miss.copy())
            x_impute = model._transform(x_miss.copy())
        rmse = RMSE(x_impute, x, mask)
        has_nan = np.isnan(x).any()   # True 表示存在 NaN

        mae = MAE(x_impute, x, mask)
        mse=MSE(x_impute, x, mask)
        # 使用安全的Wasserstein距离计算方法
        wass = safe_wasserstein_distance(x_impute, x, mask, sample_size=500)
        result={"RMSE": rmse.item(), "MAE": mae.item(), "WASS": wass,"MSE":mse.item()}
        print(model_name,':',result)
        
        # 保存结果到YAML文件
        save_results_to_yaml(result, dataset_name, model_name, p_value)
        results[model_name] = result
        
    return results

def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        torch.backends.cudnn.benchmark = True
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("未检测到GPU，使用CPU")
    
    all_results = {}
    
    # 运行所有数据集和p值的组合
    for dataset_name in args.datasets:
        all_results[dataset_name] = {}
        for p_value in args.p:
            print(f"\n{'='*50}")
            print(f"运行数据集 {dataset_name} 缺失率 {p_value}")
            print(f"{'='*50}")
            try:
                result = run_experiment(dataset_name, p_value, args.data_dir)
                all_results[dataset_name][str(p_value)] = result
            except Exception as e:
                print(f"运行 {dataset_name} 缺失率 {p_value} 时出错: {str(e)}")
                all_results[dataset_name][str(p_value)] = {"error": str(e)}
    
    # 保存结果到YAML文件
    print(f"\n保存结果到 {args.output}")
    with open(args.output, 'w', encoding='utf-8') as f:
        yaml.dump(all_results, f, allow_unicode=True, default_flow_style=False)
    
    # 打印结果摘要
    print("\n实验结果摘要:")
    print("="*50)
    for dataset_name, dataset_results in all_results.items():
        print(f"\n数据集: {dataset_name}")
        for p_value, p_results in dataset_results.items():
            print(f"  缺失率 {p_value}:")
            if "error" in p_results:
                print(f"    错误: {p_results['error']}")
            else:
                for model_name, metrics in p_results.items():
                    print(f"    {model_name}: {metrics}")

if __name__ == "__main__":
    main()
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
from utils.utils import RMSE, MAE, MSE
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
    """Load the NPZ file from the specified path and process adjacency data in edge index format"""
    try:
        data = np.load(file_path)
        required_keys = ['A', 'X_original', 'X_masked', 'mask']
        missing_keys = [key for key in required_keys if key not in data]
        
        if missing_keys:
            raise ValueError(f"NPZ file is missing required keys: {missing_keys}")
        
        # Extract data
        result = {
            'A': data['A'],           # Edge index with shape [2, number of edges]
            'X_original': data['X_original'],
            'X_masked': data['X_masked'],
            'mask': data['mask']
        }
        
        # Data validation
        num_nodes = result['X_original'].shape[0]
        
        # Validate edge index format
        if len(result['A'].shape) != 2 or result['A'].shape[0] != 2:
            raise ValueError(f"Edge index shape is incorrect: expected (2, number of edges), got {result['A'].shape}")
        
        # Validate node indices are within valid range
        max_node_idx = int(np.max(result['A']))
        if max_node_idx >= num_nodes:
            raise ValueError(f"Edge index contains invalid node {max_node_idx}, total number of nodes is {num_nodes}")
        
        # Check if mask shape is correct
        if result['mask'].shape != result['X_original'].shape:
            raise ValueError(f"Mask shape is incorrect: expected {result['X_original'].shape}, got {result['mask'].shape}")
        
        # Check for NaN values
        
        
        return result
    
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error occurred while loading data: {str(e)}")

def edge_index_to_adj(edge_index, num_nodes, edge_weight=None, undirected=True):
    """
    Convert PyG edge_index [2, E] (torch or numpy) to adjacency numpy array (num_nodes x num_nodes).
    Accumulates duplicate edges. If undirected, symmetrize the adjacency matrix.
    """
    # Convert to torch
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
    Add self-loops to edge_index and convert to adjacency matrix
    """
    # Add self-loops
    self_loops = torch.arange(num_nodes, dtype=torch.long).view(1, -1).repeat(2, 1)
    edge_index = torch.cat([torch.tensor(edge_index), self_loops], dim=1)

    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), dtype=torch.float)
    else:
        edge_weight = torch.cat([edge_weight, torch.ones(num_nodes, dtype=torch.float)], dim=0)

    # Convert to adjacency matrix
    A = edge_index_to_adj(edge_index, num_nodes, edge_weight=edge_weight, undirected=undirected)
    return A

def calculate_metrics(original, imputed, mask):
    """Calculate MSE and MAE for the masked region"""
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
    Save results to a YAML file with path format ./performance/{dataset}/{model}_{p}.yaml
    """
    # Create directory
    performance_dir = "./performance"
    dataset_dir = os.path.join(performance_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Construct file path
    file_name = f"{model_name}_{p_value}.yaml"
    file_path = os.path.join(dataset_dir, file_name)
    
    # Save results to YAML file
    with open(file_path, 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    print(f"Results saved to: {file_path}")

def safe_wasserstein_distance(x_impute, x, mask, sample_size=500):
    """
    Calculate Wasserstein distance using sample points to avoid high computational complexity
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
    """Run a single experiment"""
    file_path = os.path.join(data_dir, f"{dataset_name}_{p_value}.npz")
    if not os.path.exists(file_path):
        file_path = os.path.join(data_dir, f"{dataset_name}.npz")
        
    print(f"Loading data: {file_path}")
    dataset = load_data(file_path)
    print("Preprocessing data...")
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

    print(f"Number of nodes: {num_nodes}, Number of edges: {edge_index_np.shape[1]}")
    model_names = ['RGSImp']
    results = {}
    for model_name in model_names:
        model = models[model_name]

        if model_name not in ['mean', 'median', 'mostfrequent', 'gain', 'em', 'mice', 'miracle', 'ice', 'mice',
                              'miwae', 'RGSImp']:
            x_impute = model.fit_transform(x_miss.copy())
        elif model_name in ['RGSImp']:
            x_impute = model.fit_transform(x_miss.copy(), edge_index_np)
        else:
            model._fit(x_miss.copy())
            x_impute = model._transform(x_miss.copy())
            
        rmse = RMSE(x_impute, x, mask)
        has_nan = np.isnan(x).any()   # True indicates presence of NaN
        mae = MAE(x_impute, x, mask)
        mse = MSE(x_impute, x, mask)
        # Calculate Wasserstein distance using safe method
        wass = safe_wasserstein_distance(x_impute, x, mask, sample_size=500)
        result = {"RMSE": rmse.item(), "MAE": mae.item(), "WASS": wass, "MSE": mse.item()}
        print(f"{model_name}: {result}")
        
        # Save results to YAML file
        save_results_to_yaml(result, dataset_name, model_name, p_value)
        results[model_name] = result
        
    return results

def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        torch.backends.cudnn.benchmark = True
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("No GPU detected, using CPU")
    
    all_results = {}
    
    # Run experiments for all dataset and p-value combinations
    for dataset_name in args.datasets:
        all_results[dataset_name] = {}
        for p_value in args.p:
            print(f"\n{'='*50}")
            print(f"Running dataset {dataset_name} with missing rate {p_value}")
            print(f"{'='*50}")
            try:
                result = run_experiment(dataset_name, p_value, args.data_dir)
                all_results[dataset_name][str(p_value)] = result
            except Exception as e:
                print(f"Error running {dataset_name} with missing rate {p_value}: {str(e)}")
                all_results[dataset_name][str(p_value)] = {"error": str(e)}
    
    # Save all results to YAML file
    print(f"\nSaving all results to {args.output}")
    with open(args.output, 'w', encoding='utf-8') as f:
        yaml.dump(all_results, f, allow_unicode=True, default_flow_style=False)
    
    # Print results summary
    print("\nExperiment results summary:")
    print("="*50)
    for dataset_name, dataset_results in all_results.items():
        print(f"\nDataset: {dataset_name}")
        for p_value, p_results in dataset_results.items():
            print(f"  Missing rate {p_value}:")
            if "error" in p_results:
                print(f"    Error: {p_results['error']}")
            else:
                for model_name, metrics in p_results.items():
                    print(f"    {model_name}: {metrics}")

if __name__ == "__main__":
    main()

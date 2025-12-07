"""
完整实验脚本：复现论文中的所有实验结果

运行所有配置：
- 模型: CCNN, atten-CCNN
- 策略: SI (Subject-Independent), SD (Subject-Dependent)
- 数据窗: 0.2s, 0.4s, 0.6s, 0.8s, 1.0s

输出:
- 所有实验结果JSON文件
- 对比柱状图 (准确率、ITR)
- 显著性检验结果
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
import time

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy import stats

from config import config
from train import train_subject_independent, train_subject_dependent


class ExperimentRunner:
    """管理完整实验流程"""

    def __init__(self, models, strategies, segment_lengths, channels, device, epochs=None, patience=None, verbose=False):
        """
        Initialize experiment runner.

        Args:
            models: List of model names ['ccnn', 'atten-ccnn']
            strategies: List of strategies ['si', 'sd']
            segment_lengths: List of segment lengths in seconds
            channels: channel_loc
            device: torch device
            epochs: Training epochs (None = use config.num_epochs)
            patience: Early stopping patience
            verbose: Verbose training
        """
        self.models = models
        self.strategies = strategies
        self.segment_lengths = segment_lengths
        # Two channel configurations: 3-channel (O1, Oz, O2) and single-channel (Oz)
        self.channels_configs = channels
        self.device = device
        self.epochs = epochs
        self.patience = patience
        self.verbose = verbose

        self.results = {}  # {model: {strategy: {ch_name: {length: result}}}}
        self.output_dir = Path("experiment_results")
        self.output_dir.mkdir(exist_ok=True)

    def run_all(self):
        """Run all experiment configurations"""

        total_configs = len(self.models) * len(self.strategies) * len(self.segment_lengths) * len(self.channels_configs)
        current = 0

        print(f"\n{'='*70}")
        print(f"Running Full Experiment: {total_configs} configurations")
        print(f"Models: {self.models}")
        print(f"Strategies: {self.strategies}")
        print(f"Segment lengths: {self.segment_lengths}")
        print(f"Channels: 3-channel (O1,Oz,O2) and 1-channel (Oz)")
        print(f"{'='*70}\n")

        for model in self.models:
            self.results[model] = {}

            for strategy in self.strategies:
                self.results[model][strategy] = {}

                for channels, ch_name in self.channels_configs:
                    self.results[model][strategy][ch_name] = {}

                    for seg_len in self.segment_lengths:
                        current += 1

                        print(f"\n[{current}/{total_configs}] Running:")
                        print(f"  Model: {model}")
                        print(f"  Strategy: {strategy}")
                        print(f"  Channels: {ch_name} {channels}")
                        print(f"  Segment: {seg_len}s")

                        start_time = time.time()

                        try:
                            if strategy == 'si':
                                result = train_subject_independent(
                                    model, channels, seg_len, self.device, self.epochs, self.patience, self.verbose
                                )
                            else:  # sd
                                result = train_subject_dependent(
                                    model, channels, seg_len, self.device, self.epochs, self.patience, self.verbose
                                )

                            elapsed = time.time() - start_time
                            result['elapsed_time'] = elapsed

                            self.results[model][strategy][ch_name][seg_len] = result

                            # Save intermediate result
                            self._save_result(model, strategy, ch_name, seg_len, result)

                            print(f"\n  Accuracy: {result['mean_accuracy']*100:.2f}% ± {result['std_accuracy']*100:.2f}%")
                            print(f"  ITR: {result['itr']:.2f} bits/min")
                            print(f"  Time: {elapsed/60:.1f} min")

                        except Exception as e:
                            print(f"\n  ERROR: {e}")
                            import traceback
                            traceback.print_exc()

        print(f"\n{'='*70}")
        print("All experiments completed!")
        print(f"{'='*70}\n")

        return self.results

    def _save_result(self, model, strategy, ch_name, seg_len, result):
        """Save individual result to JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{model}_{strategy}_{ch_name}_{seg_len}s_{timestamp}.json"

        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            json.dump(result, f, indent=2)

        print(f"  Saved: {filepath}")

    def save_all_results(self):
        """Save all results to single JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.output_dir / f"full_experiment_{timestamp}.json"

        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"\nAll results saved to: {filepath}")
        return filepath


class ResultsVisualizer:
    """可视化实验结果"""

    def __init__(self, results, output_dir):
        """
        Initialize visualizer.

        Args:
            results: Results dict from ExperimentRunner
            output_dir: Directory to save figures
        """
        self.results = results
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def plot_comparison(self):
        """生成论文风格的对比图"""

        for strategy in ['si', 'sd']:
            for ch_name in ['3ch', '1ch']:
                self._plot_strategy_comparison(strategy, ch_name)

    def _plot_strategy_comparison(self, strategy, ch_name):
        """为特定策略和通道配置绘制对比图"""

        strategy_name = 'Subject-Independent' if strategy == 'si' else 'Subject-Dependent'
        ch_label = '3-channel (O1,Oz,O2)' if ch_name == '3ch' else '1-channel (Oz)'

        # Extract data
        models = list(self.results.keys())
        segment_lengths = sorted([k for k in self.results[models[0]][strategy][ch_name].keys()])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Accuracy comparison
        for model in models:
            accs = []
            stds = []
            for seg_len in segment_lengths:
                result = self.results[model][strategy][ch_name][seg_len]
                accs.append(result['mean_accuracy'] * 100)
                stds.append(result['std_accuracy'] * 100)

            x = np.arange(len(segment_lengths))
            label = model.upper().replace('-', '-')

            ax1.errorbar(x, accs, yerr=stds, marker='o', markersize=8,
                        capsize=5, capthick=2, linewidth=2, label=label)

        ax1.set_xlabel('Data Length (s)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title(f'{strategy_name} ({ch_label}): Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xticks(range(len(segment_lengths)))
        ax1.set_xticklabels([s for s in segment_lengths])
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3, linestyle='--')

        # ITR comparison
        for model in models:
            itrs = []
            for seg_len in segment_lengths:
                result = self.results[model][strategy][ch_name][seg_len]
                itrs.append(result['itr'])

            label = model.upper().replace('-', '-')
            ax2.plot(x, itrs, marker='s', markersize=8, linewidth=2, label=label)

        ax2.set_xlabel('Data Length (s)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('ITR (bits/min)', fontsize=12, fontweight='bold')
        ax2.set_title(f'{strategy_name} ({ch_label}): ITR', fontsize=14, fontweight='bold')
        ax2.set_xticks(range(len(segment_lengths)))
        ax2.set_xticklabels([s for s in segment_lengths])
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        filename = f'comparison_{strategy}_{ch_name}.png'
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {self.output_dir / filename}")

        plt.show()
        plt.close()

    def statistical_test(self):
        """进行显著性检验 (paired t-test)"""

        print(f"\n{'='*70}")
        print("Statistical Significance Test (Paired t-test)")
        print(f"{'='*70}\n")

        for strategy in ['si', 'sd']:
            strategy_name = 'Subject-Independent' if strategy == 'si' else 'Subject-Dependent'

            for ch_name in ['3ch', '1ch']:
                ch_label = '3-channel (O1,Oz,O2)' if ch_name == '3ch' else '1-channel (Oz)'
                print(f"\n--- {strategy_name} - {ch_label} ---\n")

                segment_lengths = sorted([float(k) for k in self.results['ccnn'][strategy][ch_name].keys()])

                for seg_len in segment_lengths:
                    ccnn_result = self.results['ccnn'][strategy][ch_name][seg_len]
                    atten_result = self.results['atten-ccnn'][strategy][ch_name][seg_len]

                    # Get per-subject accuracies
                    ccnn_accs = np.array(ccnn_result['per_subject'])
                    atten_accs = np.array(atten_result['per_subject'])

                    # Paired t-test
                    t_stat, p_value = stats.ttest_rel(atten_accs, ccnn_accs)

                    # Effect size (Cohen's d)
                    diff = atten_accs - ccnn_accs
                    cohens_d = diff.mean() / diff.std()

                    sig_symbol = ""
                    if p_value < 0.001:
                        sig_symbol = "***"
                    elif p_value < 0.01:
                        sig_symbol = "**"
                    elif p_value < 0.05:
                        sig_symbol = "*"

                    print(f"Segment {seg_len}s:")
                    print(f"  CCNN:       {ccnn_result['mean_accuracy']*100:.2f}% ± {ccnn_result['std_accuracy']*100:.2f}%")
                    print(f"  atten-CCNN: {atten_result['mean_accuracy']*100:.2f}% ± {atten_result['std_accuracy']*100:.2f}%")
                    print(f"  Difference: {(atten_result['mean_accuracy'] - ccnn_result['mean_accuracy'])*100:+.2f}%")
                    print(f"  t-statistic: {t_stat:.4f}")
                    print(f"  p-value: {p_value:.4f} {sig_symbol}")
                    print(f"  Cohen's d: {cohens_d:.4f}")
                    print()

        print(f"{'='*70}")
        print("Significance levels: * p<0.05, ** p<0.01, *** p<0.001")
        print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="Run full SSVEP-CNN experiment")
    parser.add_argument("--models", nargs="+", default=["ccnn", "atten-ccnn"],
                       help="Models to evaluate")
    parser.add_argument("--strategies", nargs="+", default=["si", "sd"],
                       help="Training strategies")
    parser.add_argument("--segment-lengths", nargs="+", type=float,
                       default=[0.2, 0.4, 0.6, 0.8, 1.0],
                       help="Segment lengths in seconds")
    parser.add_argument("--channels-configs", nargs="+", default=["3ch", "1ch"],
                       choices=["3ch", "1ch"],
                       help="Channel configurations: 3ch=(5,6,7), 1ch=(6)")
    parser.add_argument("--epochs", type=int, default=None,
                       help=f"Training epochs (default: {config.num_epochs})")
    parser.add_argument("--patience", type=int, default=None,
                       help=f"Early stopping patience (default: {config.patience})")
    parser.add_argument("--verbose", action="store_true",
                       help="Verbose training output")
    parser.add_argument("--skip-train", action="store_true", default=False,
                       help="Skip training, load existing results")
    parser.add_argument("--results-file", type=str, default='E:\\atten-CCNN\experiment_results\\full_experiment_20251207_015051.json',
                       help="Path to existing results JSON")
    args = parser.parse_args()

    # Setup
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Check data
    if not config.data_dir.exists():
        print(f"ERROR: Data not found at {config.data_dir}")
        print("Download from: https://github.com/mnakanishi/12JFPM_SSVEP")
        sys.exit(1)

    # Map channel config names to actual channel tuples
    all_channels_map = {
        '3ch': ((5, 6, 7), '3ch'),
        '1ch': ((6,), '1ch')
    }
    channels_configs = [all_channels_map[cfg] for cfg in args.channels_configs]

    # Run or load experiments
    if args.skip_train and args.results_file:
        print(f"Loading results from: {args.results_file}")
        with open(args.results_file, 'r') as f:
            results = json.load(f)
    else:
        # Run all experiments with selected channel configurations
        runner = ExperimentRunner(
            models=args.models,
            strategies=args.strategies,
            segment_lengths=args.segment_lengths,
            channels=channels_configs,
            device=device,
            epochs=args.epochs,
            patience=args.patience,
            verbose=args.verbose
        )

        results = runner.run_all()
        runner.save_all_results()

    # Visualize results
    visualizer = ResultsVisualizer(results, output_dir=Path("experiment_results"))
    visualizer.plot_comparison()
    visualizer.statistical_test()

    print("\n=== Experiment Complete ===")


if __name__ == "__main__":
    main()

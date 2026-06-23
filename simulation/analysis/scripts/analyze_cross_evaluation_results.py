#!/usr/bin/env python3
"""
Script to analyze cross-evaluation results and calculate exploitability scores for defender models.

This script reads the cross-evaluation results JSON file and calculates:
1. For each defender model, the worst performance (lowest win rate) against all attacker models
2. This worst performance is called the "exploitability_score" 
3. Plots the exploitability scores across training frames
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import argparse
from typing import Dict, List, Tuple, Optional
from pathlib import Path

def load_cross_evaluation_results(results_file_path: str) -> Dict:
    """
    Load cross-evaluation results from JSON file.
    
    Args:
        results_file_path: Path to the cross_evaluation_results.json file
        
    Returns:
        Dictionary containing the cross-evaluation results
    """
    if not os.path.exists(results_file_path):
        raise FileNotFoundError(f"Results file not found: {results_file_path}")
    
    try:
        with open(results_file_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        return results
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in results file: {e}")
    except Exception as e:
        raise RuntimeError(f"Error loading results file: {e}")

def load_all_evaluation_results(base_dir: str) -> Dict[str, Dict]:
    """
    Load all types of evaluation results from a directory.
    
    Args:
        base_dir: Base directory containing the evaluation result files
        
    Returns:
        Dictionary with keys: 'cross_eval', 'initial_defender', 'initial_attacker'
    """
    results = {}
    
    # Cross-evaluation results
    cross_eval_path = os.path.join(base_dir, "cross_evaluation_results.json")
    if os.path.exists(cross_eval_path):
        results['cross_eval'] = load_cross_evaluation_results(cross_eval_path)
        print(f"✓ Loaded cross-evaluation results")
    
    # Initial defender evaluation results  
    initial_def_path = os.path.join(base_dir, "initial_defender_evaluation_results.json")
    if os.path.exists(initial_def_path):
        results['initial_defender'] = load_cross_evaluation_results(initial_def_path)
        print(f"✓ Loaded initial defender evaluation results")
    
    # Initial attacker evaluation results
    initial_att_path = os.path.join(base_dir, "initial_attacker_evaluation_results.json") 
    if os.path.exists(initial_att_path):
        results['initial_attacker'] = load_cross_evaluation_results(initial_att_path)
        print(f"✓ Loaded initial attacker evaluation results")
    
    if not results:
        raise FileNotFoundError(f"No evaluation result files found in: {base_dir}")
    
    return results

def calculate_exploitability_scores(cross_eval_results: Dict, 
                                   initial_defender_results: Optional[Dict] = None) -> Tuple[List[int], List[float], Dict]:
    """
    Tính điểm exploitability cho mỗi mô hình defender, bao gồm cả initial defender như frame 0.
    
    Worst case score = điểm thưởng bảo vệ tệ nhất (tối thiểu) khi đối đầu với tất cả các mô hình tấn công
    Exploitability tương đối = điểm tệ nhất của defender - điểm tệ nhất của defender tốt nhất
    
    Args:
        cross_eval_results: Dictionary kết quả đánh giá chéo
        initial_defender_results: Kết quả đánh giá defender ban đầu để đưa vào như frame 0 (tùy chọn)
        
    Returns:
        Tuple chứa:
        - Danh sách frames cho mỗi mô hình defender
        - Danh sách điểm exploitability cho mỗi mô hình defender
        - Dictionary với thông tin chi tiết cho từng defender
    """
    if "model_info" not in cross_eval_results:
        raise ValueError("Missing 'model_info' in cross-evaluation results")
    
    if "evaluation_matrix" not in cross_eval_results:
        raise ValueError("Missing 'evaluation_matrix' in cross-evaluation results")
    
    defender_models = cross_eval_results["model_info"]["defender_models"]
    evaluation_matrix = cross_eval_results["evaluation_matrix"]
    
    # Khởi tạo cấu trúc dữ liệu
    defender_frames = []
    worst_case_scores = []  # Lưu điểm tệ nhất của mỗi defender
    detailed_breakdown = {}
    
    # Thêm initial defender là frame 0 nếu được cung cấp
    if initial_defender_results and "evaluation_matrix" in initial_defender_results:
        try:
            _, def_rewards, initial_analysis = analyze_initial_defender_results(initial_defender_results)
            if def_rewards:
                # Initial defender exploitability = worst performance against all attackers
                initial_worst_case = initial_analysis["min_defender_reward"]
                
                defender_frames.append(0)  # Frame 0 cho initial defender
                worst_case_scores.append(initial_worst_case)
                
                detailed_breakdown["initial"] = {
                    "defender_info": {
                        "frames": 0,
                        "frames_label": "Initial (Random)",
                        "type": "random_policy"
                    },
                    "worst_case_score": initial_worst_case,
                    "average_defender_reward": initial_analysis["avg_defender_reward"],
                    "best_defender_reward": initial_analysis["max_defender_reward"],
                    "worst_defender_reward": initial_analysis["min_defender_reward"],
                    "num_matches": initial_analysis["num_matches"],
                    "all_match_results": initial_analysis["attacker_breakdown"]
                }
                
                print(f"Initial Defender (Random Policy):")
                print(f"  Worst Case Score: {initial_worst_case:.2f}")
                print(f"  Average Defender Reward: {initial_analysis['avg_defender_reward']:.2f}")
                print(f"  Best Defender Reward: {initial_analysis['max_defender_reward']:.2f}")
                print(f"  Matches evaluated: {initial_analysis['num_matches']}")
                
                strongest_attacker = initial_analysis["strongest_attacker"]
                print(f"  Worst against: Attacker {strongest_attacker['attacker_frames_label']} frames ({strongest_attacker['defender_reward']:.2f})")
                print()
        except Exception as e:
            print(f"Warning: Could not process initial defender results: {e}")
    
    # Nhóm kết quả theo defender model
    defender_results = {}
    for result in evaluation_matrix:
        if "error" in result or "results" not in result:
            continue  # Bỏ qua các đánh giá thất bại
            
        def_idx = result["defender_model_index"]
        att_idx = result["attacker_model_index"]
        defender_reward = result["results"].get("avg_defender_reward", 0.0)
        
        if def_idx not in defender_results:
            defender_results[def_idx] = []
        
        defender_results[def_idx].append({
            "attacker_index": att_idx,
            "attacker_frames": result["attacker_model"]["frames"],
            "attacker_frames_label": result["attacker_model"]["frames_label"],
            "defender_reward": defender_reward,
            "attacker_reward": result["results"].get("avg_attacker_reward", 0.0)
        })
    
    # Tính worst case score cho mỗi defender
    for def_idx in sorted(defender_results.keys()):
        defender_info = defender_models[def_idx]
        defender_frame_count = defender_info["frames"]
        
        # Lấy tất cả defender rewards của defender này khi đối đầu với các attacker khác nhau
        defender_rewards = [match["defender_reward"] for match in defender_results[def_idx]]
        
        if not defender_rewards:
            continue  # Bỏ qua nếu không có kết quả hợp lệ
        
        # Worst case score = hiệu suất tệ nhất (defender reward tối thiểu)
        worst_case_score = min(defender_rewards)
        avg_defender_reward = np.mean(defender_rewards)
        
        defender_frames.append(defender_frame_count)
        worst_case_scores.append(worst_case_score)
        
        # Lưu trữ thông tin chi tiết
        detailed_breakdown[def_idx] = {
            "defender_info": defender_info,
            "worst_case_score": worst_case_score,
            "average_defender_reward": avg_defender_reward,
            "best_defender_reward": max(defender_rewards),
            "worst_defender_reward": worst_case_score,
            "num_matches": len(defender_rewards),
            "all_match_results": defender_results[def_idx]
        }
        
        print(f"Defender {defender_info['frames_label']} frames:")
        print(f"  Worst Case Score: {worst_case_score:.2f}")
        print(f"  Average Defender Reward: {avg_defender_reward:.2f}")
        print(f"  Best Defender Reward: {max(defender_rewards):.2f}")
        print(f"  Matches evaluated: {len(defender_rewards)}")
        
        # Hiển thị attacker tệ nhất
        worst_match = min(defender_results[def_idx], key=lambda x: x["defender_reward"])
        print(f"  Worst against: Attacker {worst_match['attacker_frames_label']} frames ({worst_match['defender_reward']:.2f})")
        print()
    
    # Tính exploitability tương đối
    if worst_case_scores:
        # Tìm worst case score tốt nhất (cao nhất) trong tất cả defenders - đây là mốc so sánh
        best_worst_case_score = max(worst_case_scores)
        
        # Tính exploitability tương đối: worst_case_của_defender - worst_case_tốt_nhất
        # Giá trị âm càng lớn cho thấy defender càng dễ bị khai thác (exploitable)
        exploitability_scores = [score - best_worst_case_score for score in worst_case_scores]
        
        # Cập nhật thông tin chi tiết với exploitability score
        for i, (idx, score) in enumerate(zip(detailed_breakdown.keys(), exploitability_scores)):
            if i < len(worst_case_scores):
                detailed_breakdown[idx]["exploitability_score"] = score
                detailed_breakdown[idx]["worst_case_score"] = worst_case_scores[i]
                detailed_breakdown[idx]["best_worst_case_benchmark"] = best_worst_case_score
    else:
        exploitability_scores = []
    
    return defender_frames, exploitability_scores, detailed_breakdown

def plot_exploitability_scores(defender_frames: List[int], 
                              exploitability_scores: List[float],
                              detailed_breakdown: Dict,
                              output_dir: Optional[str] = None,
                              show_plot: bool = True,
                              max_frames: Optional[int] = None,
                              small_font: bool = False) -> None:
    """
    Plot exploitability scores across training frames.
    
    Args:
        defender_frames: List of frame counts for each defender model
        exploitability_scores: List of relative exploitability scores
        detailed_breakdown: Dictionary with detailed information
        output_dir: Directory to save the plot (optional)
        show_plot: Whether to display the plot
        max_frames: Maximum frames to include in the plot (optional)
        small_font: Whether to use smaller font sizes (optional)
    """
    if not defender_frames or not exploitability_scores:
        print("No data to plot")
        return
    
    # Filter data if max_frames is specified
    if max_frames is not None:
        # Create masks for values <= max_frames
        mask = [frame <= max_frames for frame in defender_frames]
        defender_frames = [frame for i, frame in enumerate(defender_frames) if mask[i]]
        exploitability_scores = [score for i, score in enumerate(exploitability_scores) if mask[i]]
        
        if not defender_frames:
            print(f"No data to plot after filtering to max_frames={max_frames}")
            return
    
    # Set font sizes based on the small_font parameter
    if small_font:
        title_font_size = 32
        axis_label_font_size = 28
        tick_font_size = 24
        annotation_font_size = 24
        legend_font_size = 28
        marker_size = 16
        star_marker_size = 40
        line_width = 3
        title_pad = 50
    else:
        title_font_size = 48
        axis_label_font_size = 44
        tick_font_size = 38
        annotation_font_size = 38
        legend_font_size = 48
        marker_size = 22
        star_marker_size = 55
        line_width = 5
        title_pad = 80
    
    # Sort data by frames
    sorted_data = sorted(zip(defender_frames, exploitability_scores))
    frames_sorted, rel_exploitability_sorted = zip(*sorted_data)
    
    # Collect worst case scores
    worst_case_scores = []
    for frame in frames_sorted:
        # Find matching index in detailed_breakdown
        for idx, info in detailed_breakdown.items():
            if idx == "initial" and frame == 0:
                worst_case_scores.append(info["worst_case_score"])
                break
            elif idx != "initial" and "defender_info" in info and info["defender_info"]["frames"] == frame:
                worst_case_scores.append(info["worst_case_score"])
                break
    
    # Create figure with larger size
    plt.figure(figsize=(30, 16))
    
    # Create subplots for two charts with more space at top for titles
    fig_height = 28 if not small_font else 24
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(30, fig_height), sharex=True)
    
    # Chart 1: Worst Case Scores
    ax1.plot(frames_sorted, worst_case_scores, 'b-o', linewidth=line_width, markersize=marker_size, label='Worst Case Score')
    
    # Find defender with best worst case
    best_idx = worst_case_scores.index(max(worst_case_scores))
    best_frame = frames_sorted[best_idx]
    best_score = worst_case_scores[best_idx]
    
    # Highlight the best defender with special marker
    ax1.plot(best_frame, best_score, 'r*', markersize=star_marker_size, label='Best Defender')
    
    # Add reference lines from best point to axes
    ax1.axvline(x=best_frame, color='red', linestyle='--', alpha=0.5, linewidth=line_width-1)
    ax1.axhline(y=best_score, color='red', linestyle='--', alpha=0.5, linewidth=line_width-1)
    
    # Add annotations for Worst Case points
    for i, (frame, score) in enumerate(zip(frames_sorted, worst_case_scores)):
        y_offset = 60 if i % 2 == 0 else -75  # Increased distance
        if small_font:
            y_offset = 40 if i % 2 == 0 else -55
        ax1.annotate(f'{score:.2f}', 
                    (frame, score), 
                    textcoords="offset points", 
                    xytext=(0, y_offset), 
                    ha='center', fontsize=annotation_font_size, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="gray", alpha=0.9),
                    arrowprops=dict(arrowstyle='->', lw=2, color='gray', alpha=0.7))
    
    # Add training step label for best point at bottom
    if best_frame >= 1000000:
        frame_label = f"{best_frame/1000000:.1f}M"
    else:
        frame_label = f"{best_frame/1000:.0f}K"
    ax1.annotate(frame_label, 
                (best_frame, min(worst_case_scores)), 
                xytext=(0, -120 if not small_font else -80), 
                textcoords="offset points",
                ha='center', fontsize=annotation_font_size, fontweight='bold', color='red')
    
    # Set labels and title for chart 1
    ax1.set_ylabel('Worst Case Score', fontsize=axis_label_font_size, fontweight='bold')
    ax1.set_title('Defender Performance in Worst Case Scenario', 
                fontsize=title_font_size, fontweight='bold', pad=title_pad)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.5, linewidth=line_width-2)
    
    # Increase legend font size for chart 1
    legend1 = ax1.legend(fontsize=legend_font_size, loc='best', frameon=True, framealpha=0.9)
    legend1.get_frame().set_linewidth(3 if not small_font else 2)
    
    # Chart 2: Relative Exploitability
    ax2.plot(frames_sorted, rel_exploitability_sorted, 'g-o', linewidth=line_width, markersize=marker_size, label='Relative Exploitability')
    
    # Highlight the best relative exploitability point (= 0 for best defender)
    best_rel_idx = rel_exploitability_sorted.index(max(rel_exploitability_sorted))
    ax2.plot(frames_sorted[best_rel_idx], rel_exploitability_sorted[best_rel_idx], 'r*', markersize=star_marker_size, label='Best Defender')
    
    # Add vertical reference line from best point in exploitability chart
    ax2.axvline(x=frames_sorted[best_rel_idx], color='red', linestyle='--', alpha=0.5, linewidth=line_width-1)
    
    # Add annotations for Exploitability points
    for i, (frame, score) in enumerate(zip(frames_sorted, rel_exploitability_sorted)):
        y_offset = 60 if i % 2 == 0 else -75  # Increased distance
        if small_font:
            y_offset = 40 if i % 2 == 0 else -55
        ax2.annotate(f'{score:.2f}', 
                    (frame, score), 
                    textcoords="offset points", 
                    xytext=(0, y_offset), 
                    ha='center', fontsize=annotation_font_size, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="gray", alpha=0.9),
                    arrowprops=dict(arrowstyle='->', lw=2, color='gray', alpha=0.7))
    
    # Convert training steps to more readable units (K/M)
    x_labels = []
    for frames in frames_sorted:
        if frames >= 1000000:
            x_labels.append(f"{frames/1000000:.1f}M")
        else:
            x_labels.append(f"{frames/1000:.0f}K")
    
    # Set labels and title for chart 2
    ax2.set_xlabel('Training Steps', fontsize=axis_label_font_size, fontweight='bold')
    ax2.set_ylabel('Relative Exploitability', fontsize=axis_label_font_size, fontweight='bold')
    ax2.set_title('Defender Relative Exploitability', 
                fontsize=title_font_size, fontweight='bold', pad=title_pad)
    
    # Set x-axis ticks with proper training step labels
    ax2.set_xticks(frames_sorted)
    ax2.set_xticklabels(x_labels, rotation=45, fontsize=tick_font_size)
    ax2.tick_params(axis='both', which='major', labelsize=tick_font_size)
    ax1.tick_params(axis='both', which='major', labelsize=tick_font_size)
    
    # Add grid and reference line at y=0
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5, linewidth=line_width-2)
    
    # Increase legend font size for chart 2
    legend2 = ax2.legend(fontsize=legend_font_size, loc='best', frameon=True, framealpha=0.9)
    legend2.get_frame().set_linewidth(3 if not small_font else 2)
    
    # Adjust layout and spacing
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.5, top=0.95)  # Increase spacing between subplots and from top
    
    # Save plot if output directory specified
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
        # Save worst case chart
        plot_path = os.path.join(output_dir, "worst_case_and_exploitability.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {plot_path}")
        
        # Save as PDF
        pdf_path = os.path.join(output_dir, "worst_case_and_exploitability.pdf") 
        plt.savefig(pdf_path, bbox_inches='tight')
        print(f"Plot saved to: {pdf_path}")
    
    if show_plot:
        plt.show()

def save_detailed_analysis(detailed_breakdown: Dict, 
                          cross_eval_metadata: Dict,
                          output_file: str) -> None:
    """
    Save detailed analysis results to JSON file.
    
    Args:
        detailed_breakdown: Dictionary with detailed information
        cross_eval_metadata: Metadata from cross-evaluation  
        output_file: Path to save the analysis results
    """
    # Collect statistics data from worst case scores and exploitability
    worst_case_scores = []
    exploitability_scores = []
    
    for info in detailed_breakdown.values():
        if "worst_case_score" in info:
            worst_case_scores.append(info["worst_case_score"])
        if "exploitability_score" in info:
            exploitability_scores.append(info["exploitability_score"])
    
    # Summary statistics
    summary_stats = {}
    
    if worst_case_scores:
        summary_stats["worst_case_scores"] = {
            "min": min(worst_case_scores),
            "max": max(worst_case_scores),
            "mean": float(np.mean(worst_case_scores)),
            "median": float(np.median(worst_case_scores)),
            "std": float(np.std(worst_case_scores))
        }
    
    if exploitability_scores:
        summary_stats["exploitability_scores"] = {
            "min": min(exploitability_scores),
            "max": max(exploitability_scores),
            "mean": float(np.mean(exploitability_scores)),
            "median": float(np.median(exploitability_scores)),
            "std": float(np.std(exploitability_scores))
        }
    
    # Find the best models
    best_models = {}
    
    if detailed_breakdown:
        # Defender with highest worst case (best)
        best_worst_case_idx = max(detailed_breakdown.keys(), 
                                key=lambda x: detailed_breakdown[x].get("worst_case_score", -float("inf")))
        
        # Defender with highest relative exploitability (least exploitable)
        least_exploitable_idx = max(detailed_breakdown.keys(), 
                                  key=lambda x: detailed_breakdown[x].get("exploitability_score", -float("inf")))
        
        # Save information about best model
        if best_worst_case_idx in detailed_breakdown:
            # Find strongest attacker against this best defender
            best_defender_matches = detailed_breakdown[best_worst_case_idx].get("all_match_results", [])
            strongest_attacker_match = min(best_defender_matches, key=lambda x: x["defender_reward"]) if best_defender_matches else None
            
            best_models["best_worst_case_model"] = {
                "index": best_worst_case_idx,
                "frames": detailed_breakdown[best_worst_case_idx]["defender_info"]["frames"] 
                          if "defender_info" in detailed_breakdown[best_worst_case_idx] else "unknown",
                "frames_label": detailed_breakdown[best_worst_case_idx]["defender_info"]["frames_label"] 
                               if "defender_info" in detailed_breakdown[best_worst_case_idx] else "unknown",
                "worst_case_score": detailed_breakdown[best_worst_case_idx].get("worst_case_score", "unknown"),
                "exploitability_score": detailed_breakdown[best_worst_case_idx].get("exploitability_score", "unknown"),
                "strongest_attacker_against": {
                    "attacker_index": strongest_attacker_match["attacker_index"] if strongest_attacker_match else "unknown",
                    "attacker_frames": strongest_attacker_match["attacker_frames"] if strongest_attacker_match else "unknown", 
                    "attacker_frames_label": strongest_attacker_match["attacker_frames_label"] if strongest_attacker_match else "unknown",
                    "defender_reward_vs_this_attacker": strongest_attacker_match["defender_reward"] if strongest_attacker_match else "unknown",
                    "attacker_reward_vs_this_attacker": strongest_attacker_match["attacker_reward"] if strongest_attacker_match else "unknown"
                } if strongest_attacker_match else "no_matches_found"
            }
        
        if least_exploitable_idx in detailed_breakdown:
            # Find strongest attacker against least exploitable defender
            least_exploitable_matches = detailed_breakdown[least_exploitable_idx].get("all_match_results", [])
            strongest_vs_least_exploitable = min(least_exploitable_matches, key=lambda x: x["defender_reward"]) if least_exploitable_matches else None
            
            best_models["least_exploitable_model"] = {
                "index": least_exploitable_idx,
                "frames": detailed_breakdown[least_exploitable_idx]["defender_info"]["frames"] 
                          if "defender_info" in detailed_breakdown[least_exploitable_idx] else "unknown",
                "frames_label": detailed_breakdown[least_exploitable_idx]["defender_info"]["frames_label"] 
                               if "defender_info" in detailed_breakdown[least_exploitable_idx] else "unknown",
                "worst_case_score": detailed_breakdown[least_exploitable_idx].get("worst_case_score", "unknown"),
                "exploitability_score": detailed_breakdown[least_exploitable_idx].get("exploitability_score", "unknown"),
                "strongest_attacker_against": {
                    "attacker_index": strongest_vs_least_exploitable["attacker_index"] if strongest_vs_least_exploitable else "unknown",
                    "attacker_frames": strongest_vs_least_exploitable["attacker_frames"] if strongest_vs_least_exploitable else "unknown", 
                    "attacker_frames_label": strongest_vs_least_exploitable["attacker_frames_label"] if strongest_vs_least_exploitable else "unknown",
                    "defender_reward_vs_this_attacker": strongest_vs_least_exploitable["defender_reward"] if strongest_vs_least_exploitable else "unknown",
                    "attacker_reward_vs_this_attacker": strongest_vs_least_exploitable["attacker_reward"] if strongest_vs_least_exploitable else "unknown"
                } if strongest_vs_least_exploitable else "no_matches_found"
            }
    
    # Create best matchup summary
    best_matchup = {}
    if best_models.get("best_worst_case_model") and best_models["best_worst_case_model"].get("strongest_attacker_against"):
        best_defender = best_models["best_worst_case_model"]
        strongest_attacker = best_defender["strongest_attacker_against"]
        
        if strongest_attacker != "no_matches_found":
            best_matchup = {
                "best_defender": {
                    "index": best_defender["index"],
                    "frames": best_defender["frames"],
                    "frames_label": best_defender["frames_label"],
                    "worst_case_score": best_defender["worst_case_score"],
                    "exploitability_score": best_defender["exploitability_score"]
                },
                "strongest_attacker_vs_best": {
                    "attacker_index": strongest_attacker["attacker_index"],
                    "attacker_frames": strongest_attacker["attacker_frames"],
                    "attacker_frames_label": strongest_attacker["attacker_frames_label"]
                },
                "matchup_results": {
                    "defender_reward": strongest_attacker["defender_reward_vs_this_attacker"],
                    "attacker_reward": strongest_attacker["attacker_reward_vs_this_attacker"],
                    "description": f"Best defender ({best_defender['frames_label']} frames) vs strongest attacker ({strongest_attacker['attacker_frames_label']} frames)"
                }
            }

    analysis_results = {
        "analysis_metadata": {
            "analysis_timestamp": cross_eval_metadata.get("evaluation_timestamp", "Unknown"),
            "original_scenario": cross_eval_metadata.get("scenario", "Unknown"),
            "original_penalty_val": cross_eval_metadata.get("penalty_val", "Unknown"),
            "original_rmax_val": cross_eval_metadata.get("rmax_val", "Unknown"),
            "num_episodes_per_match": cross_eval_metadata.get("num_episodes_per_match", "Unknown"),
            "total_defender_models": cross_eval_metadata.get("total_defender_models", 0),
            "total_attacker_models": cross_eval_metadata.get("total_attacker_models", 0)
        },
        "summary_statistics": summary_stats,
        "best_models": best_models,
        "best_matchup": best_matchup,
        "exploitability_analysis": detailed_breakdown
    }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)
        print(f"Detailed analysis saved to: {output_file}")
    except Exception as e:
        print(f"Error saving detailed analysis: {e}")

def print_summary_statistics(detailed_breakdown: Dict) -> None:
    """
    In thống kê tóm tắt của phân tích exploitability.
    
    Args:
        detailed_breakdown: Dictionary với thông tin chi tiết
    """
    if not detailed_breakdown:
        print("Không có dữ liệu cho thống kê tóm tắt!")
        return
    
    # Thu thập điểm worst case và exploitability
    worst_case_scores = []
    exploitability_scores = []
    for info in detailed_breakdown.values():
        if "worst_case_score" in info:
            worst_case_scores.append(info["worst_case_score"])
        if "exploitability_score" in info:
            exploitability_scores.append(info["exploitability_score"])
    
    if not worst_case_scores:
        print("Không tìm thấy dữ liệu điểm worst case!")
        return
        
    print("\n" + "="*60)
    print("SUMMARY STATISTICS FOR EXPLOITABILITY ANALYSIS")
    print("="*60)
    
    print(f"Total number of defender models analyzed: {len(detailed_breakdown)}")
    
    print("\n-- Worst Case Scores --")
    print(f"Range: {min(worst_case_scores):.2f} - {max(worst_case_scores):.2f}")
    print(f"Average: {np.mean(worst_case_scores):.2f}")
    print(f"Median: {np.median(worst_case_scores):.2f}")
    print(f"Standard deviation: {np.std(worst_case_scores):.2f}")
    
    print("\n-- Relative Exploitability --")
    print(f"Range: {min(exploitability_scores):.2f} - {max(exploitability_scores):.2f}")
    print(f"Average: {np.mean(exploitability_scores):.2f}")
    print(f"Median: {np.median(exploitability_scores):.2f}")
    print(f"Standard deviation: {np.std(exploitability_scores):.2f}")
    
    # Find models most and least exploitable
    best_worst_case_idx = max(detailed_breakdown.keys(), 
                            key=lambda x: detailed_breakdown[x].get("worst_case_score", -float("inf")))
    
    # Defender with lowest worst case score is most exploitable
    most_exploitable_idx = min(detailed_breakdown.keys(), 
                              key=lambda x: detailed_breakdown[x].get("worst_case_score", float("inf")))
    
    # Defender with highest relative exploitability is least exploitable
    least_exploitable_idx = max(detailed_breakdown.keys(), 
                               key=lambda x: detailed_breakdown[x].get("exploitability_score", -float("inf")))
    
    best_worst_case = detailed_breakdown[best_worst_case_idx]
    most_exploitable = detailed_breakdown[most_exploitable_idx]
    least_exploitable = detailed_breakdown[least_exploitable_idx]
    
    print(f"\nMost exploitable model (Lowest Worst Case Score):")
    if "defender_info" in most_exploitable:
        print(f"  {most_exploitable['defender_info']['frames_label']} frames")
    print(f"  Worst Case Score: {most_exploitable['worst_case_score']:.2f}")
    print(f"  Relative Exploitability: {most_exploitable['exploitability_score']:.2f}")
    print(f"  → This defender has the WORST performance against the strongest attacker")
    
    print(f"\nLeast exploitable model (Highest Relative Exploitability):")
    if "defender_info" in least_exploitable:
        print(f"  {least_exploitable['defender_info']['frames_label']} frames")
    print(f"  Worst Case Score: {least_exploitable['worst_case_score']:.2f}")
    print(f"  Relative Exploitability: {least_exploitable['exploitability_score']:.2f}")
    print(f"  → This defender has the BEST performance in the worst-case scenario against all attackers")
    
    print(f"\nModel with best worst case score:")
    if "defender_info" in best_worst_case:
        print(f"  {best_worst_case['defender_info']['frames_label']} frames")
    print(f"  Worst Case Score: {best_worst_case['worst_case_score']:.2f}")
    print(f"  Relative Exploitability: {best_worst_case['exploitability_score']:.2f}")
    print(f"  → This is the benchmark for calculating relative exploitability")
    
    print("="*60)
    print(f"🏆 BEST DEFENDER: {least_exploitable['defender_info']['frames_label']} frames with relative exploitability {least_exploitable['exploitability_score']:.2f}")
    print("="*60)

def print_initial_defender_summary(analysis: Dict) -> None:
    """Print summary for initial defender analysis."""
    print(f"\nRandom Defender Performance Summary:")
    print(f"  Average reward against all attackers: {analysis['avg_defender_reward']:.2f}")
    print(f"  Best performance: {analysis['max_defender_reward']:.2f}")
    print(f"  Worst performance: {analysis['min_defender_reward']:.2f}")
    print(f"  Standard deviation: {analysis['std_defender_reward']:.2f}")
    print(f"  Total matches: {analysis['num_matches']}")
    
    strongest = analysis['strongest_attacker']
    weakest = analysis['weakest_attacker']
    print(f"  Strongest attacker: {strongest['attacker_frames_label']} (reward: {strongest['defender_reward']:.2f})")
    print(f"  Weakest attacker: {weakest['attacker_frames_label']} (reward: {weakest['defender_reward']:.2f})")

def print_initial_attacker_summary(analysis: Dict) -> None:
    """Print summary for initial attacker analysis."""
    print(f"\nDefenders vs Random Attacker Performance Summary:")
    print(f"  Average defender reward: {analysis['avg_defender_reward']:.2f}")
    print(f"  Best defender performance: {analysis['max_defender_reward']:.2f}")
    print(f"  Worst defender performance: {analysis['min_defender_reward']:.2f}")
    print(f"  Standard deviation: {analysis['std_defender_reward']:.2f}")
    print(f"  Total matches: {analysis['num_matches']}")
    
    strongest = analysis['strongest_defender']
    weakest = analysis['weakest_defender']
    print(f"  Strongest defender: {strongest['defender_frames_label']} (reward: {strongest['defender_reward']:.2f})")
    print(f"  Weakest defender: {weakest['defender_frames_label']} (reward: {weakest['defender_reward']:.2f})")

def analyze_initial_defender_results(initial_def_results: Dict) -> Tuple[List[int], List[float], Dict]:
    """
    Analyze initial (random) defender evaluation results.
    
    Args:
        initial_def_results: Initial defender evaluation results dictionary
        
    Returns:
        Tuple of (attacker_frames_list, defender_rewards_list, analysis_dict)
    """
    if "evaluation_matrix" not in initial_def_results:
        raise ValueError("Missing 'evaluation_matrix' in initial defender results")
    
    evaluation_matrix = initial_def_results["evaluation_matrix"]
    
    # Collect all defender rewards against different attackers
    attacker_frames = []
    defender_rewards = []
    attacker_breakdown = []
    
    for result in evaluation_matrix:
        if "error" in result or "results" not in result:
            continue
        
        defender_reward = result["results"].get("avg_defender_reward", 0.0)
        att_frames = result["attacker_model"]["frames"]
        
        attacker_frames.append(att_frames)
        defender_rewards.append(defender_reward)
        
        attacker_breakdown.append({
            "attacker_frames": att_frames,
            "attacker_frames_label": result["attacker_model"]["frames_label"],
            "defender_reward": defender_reward,
            "win_rate": result["results"].get("defender_win_rate", 0.0)
        })
    
    if not defender_rewards:
        return [], [], {"error": "No valid evaluation results found"}
    
    # Calculate statistics
    analysis = {
        "type": "random_defender",
        "avg_defender_reward": np.mean(defender_rewards),
        "min_defender_reward": min(defender_rewards),  # Worst performance
        "max_defender_reward": max(defender_rewards),  # Best performance
        "std_defender_reward": np.std(defender_rewards),
        "num_matches": len(defender_rewards),
        "attacker_breakdown": attacker_breakdown
    }
    
    # Find strongest and weakest attackers against random defender
    worst_match = min(attacker_breakdown, key=lambda x: x["defender_reward"])
    best_match = max(attacker_breakdown, key=lambda x: x["defender_reward"])
    
    analysis["strongest_attacker"] = worst_match
    analysis["weakest_attacker"] = best_match
    
    return attacker_frames, defender_rewards, analysis

def analyze_initial_attacker_results(initial_att_results: Dict) -> Tuple[List[int], List[float], Dict]:
    """
    Analyze initial (random) attacker evaluation results.
    
    Args:
        initial_att_results: Initial attacker evaluation results dictionary
        
    Returns:
        Tuple of (defender_frames_list, defender_rewards_list, analysis_dict)
    """
    if "evaluation_matrix" not in initial_att_results:
        raise ValueError("Missing 'evaluation_matrix' in initial attacker results")
    
    evaluation_matrix = initial_att_results["evaluation_matrix"]
    
    # Collect all defender rewards against random attacker
    defender_frames = []
    defender_rewards = []
    defender_breakdown = []
    
    for result in evaluation_matrix:
        if "error" in result or "results" not in result:
            continue
        
        defender_reward = result["results"].get("avg_defender_reward", 0.0)
        def_frames = result["defender_model"]["frames"]
        
        defender_frames.append(def_frames)
        defender_rewards.append(defender_reward)
        
        defender_breakdown.append({
            "defender_frames": def_frames,
            "defender_frames_label": result["defender_model"]["frames_label"],
            "defender_reward": defender_reward,
            "win_rate": result["results"].get("defender_win_rate", 0.0)
        })
    
    if not defender_rewards:
        return [], [], {"error": "No valid evaluation results found"}
    
    # Calculate statistics
    analysis = {
        "type": "random_attacker",
        "avg_defender_reward": np.mean(defender_rewards),
        "max_defender_reward": max(defender_rewards),
        "min_defender_reward": min(defender_rewards),
        "std_defender_reward": np.std(defender_rewards),
        "num_matches": len(defender_rewards),
        "defender_breakdown": defender_breakdown
    }
    
    # Find strongest and weakest defenders against random attacker
    strongest_idx = np.argmax(defender_rewards)
    weakest_idx = np.argmin(defender_rewards)
    
    analysis["strongest_defender"] = defender_breakdown[strongest_idx]
    analysis["weakest_defender"] = defender_breakdown[weakest_idx]
    
    return defender_frames, defender_rewards, analysis

def main():
    """Main function to run the comprehensive analysis."""
    parser = argparse.ArgumentParser(description="Analyze cross-evaluation results and calculate exploitability scores")
    
    parser.add_argument("--results_dir", 
                       type=str,
                       default="./models_torchrl_MAPPO_P40_R10_Senarior_2_3_million_MAPPO_improve_decoy/P40.0_R10.0/",
                       help="Directory containing evaluation result files")
    
    parser.add_argument("--results_file", 
                       type=str,
                       help="Path to specific cross_evaluation_results.json file (overrides results_dir)")
    
    parser.add_argument("--output_dir",
                       type=str, 
                       default="./analysis_results",
                       help="Directory to save analysis results and plots")
    
    parser.add_argument("--no_plot",
                       action="store_true",
                       help="Skip displaying the plot")
    
    parser.add_argument("--max_frames",
                       type=int,
                       help="Maximum training steps to include in the plot (filter out higher values)")
    
    parser.add_argument("--small_font",
                       action="store_true",
                       help="Use smaller font sizes for plots")
    
    args = parser.parse_args()
    
    print("="*70)
    print("COMPREHENSIVE EVALUATION ANALYSIS")
    print("="*70)
    
    try:
        if args.results_file:
            # Legacy mode: single file analysis
            print(f"Loading single file: {args.results_file}")
            cross_eval_results = load_cross_evaluation_results(args.results_file)
            all_results = {'cross_eval': cross_eval_results}
        else:
            # New mode: load all available results from directory
            print(f"Loading all results from: {args.results_dir}")
            all_results = load_all_evaluation_results(args.results_dir)
        
        print(f"✓ Successfully loaded {len(all_results)} result set(s)")
        
        # Analyze each type of results
        print("\n" + "="*50)
        print("ANALYSIS RESULTS")
        print("="*50)
        
        # Cross-evaluation analysis
        if 'cross_eval' in all_results:
            print("\n--- Cross-Evaluation Analysis ---")
            initial_def_for_baseline = all_results.get('initial_defender', None)
            defender_frames, exploitability_scores, detailed_breakdown = calculate_exploitability_scores(
                all_results['cross_eval'], 
                initial_def_for_baseline
            )
            
            if defender_frames:
                print(f"✓ Calculated exploitability scores for {len(defender_frames)} defender models (including baseline)")
                print_summary_statistics(detailed_breakdown)
                
                # If max_frames is specified, show message
                if args.max_frames:
                    print(f"\nFiltering plot to show only models with <= {args.max_frames} training steps")
                    original_count = len(defender_frames)
                    filtered_count = len([f for f in defender_frames if f <= args.max_frames])
                    print(f"Including {filtered_count} out of {original_count} models")
                
                # If small_font is specified, show message
                if args.small_font:
                    print("\nUsing smaller font sizes for better fit in publications")
                
                # Create traditional exploitability plot
                plot_exploitability_scores(
                    defender_frames=defender_frames,
                    exploitability_scores=exploitability_scores, 
                    detailed_breakdown=detailed_breakdown,
                    output_dir=args.output_dir,
                    show_plot=not args.no_plot,
                    max_frames=args.max_frames,
                    small_font=args.small_font
                )
        
        # Initial defender analysis
        if 'initial_defender' in all_results:
            print("\n--- Random Defender vs Trained Attackers Analysis ---")
            try:
                att_frames, def_rewards, analysis = analyze_initial_defender_results(all_results['initial_defender'])
                if att_frames:
                    print(f"✓ Analyzed random defender performance against {len(att_frames)} trained attackers")
                    print_initial_defender_summary(analysis)
                else:
                    print("No attacker frames found in initial defender results.")
            except Exception as e:
                print(f"✗ Error analyzing initial defender results: {e}")
        
        # Initial attacker analysis  
        if 'initial_attacker' in all_results:
            print("\n--- Trained Defenders vs Random Attacker Analysis ---")
            try:
                def_frames, def_rewards, analysis = analyze_initial_attacker_results(all_results['initial_attacker'])
                if def_frames:
                    print(f"✓ Analyzed {len(def_frames)} trained defenders vs random attacker")
                    print_initial_attacker_summary(analysis)
                else:
                    print("No defender frames found in initial attacker results.")
            except Exception as e:
                print(f"✗ Error analyzing initial attacker results: {e}")
        
        # Save detailed analysis
        print(f"\nSaving detailed analysis...")
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Save all analysis results
        combined_analysis = {}
        
        if 'cross_eval' in all_results:
            try:
                initial_def_for_baseline = all_results.get('initial_defender', None)
                _, _, detailed = calculate_exploitability_scores(
                    all_results['cross_eval'], initial_def_for_baseline
                )
                
                # Add best matchup information to comprehensive analysis
                best_matchup_info = {}
                if detailed:
                    # Find best defender
                    best_worst_case_idx = max(detailed.keys(), 
                                            key=lambda x: detailed[x].get("worst_case_score", -float("inf")))
                    
                    if best_worst_case_idx in detailed:
                        best_defender_info = detailed[best_worst_case_idx]
                        matches = best_defender_info.get("all_match_results", [])
                        strongest_match = min(matches, key=lambda x: x["defender_reward"]) if matches else None
                        
                        if strongest_match:
                            best_matchup_info = {
                                "best_defender": {
                                    "index": best_worst_case_idx,
                                    "frames": best_defender_info["defender_info"]["frames"],
                                    "frames_label": best_defender_info["defender_info"]["frames_label"],
                                    "worst_case_score": best_defender_info.get("worst_case_score"),
                                    "exploitability_score": best_defender_info.get("exploitability_score")
                                },
                                "strongest_attacker_vs_best": {
                                    "attacker_index": strongest_match["attacker_index"],
                                    "attacker_frames": strongest_match["attacker_frames"],
                                    "attacker_frames_label": strongest_match["attacker_frames_label"]
                                },
                                "matchup_results": {
                                    "defender_reward": strongest_match["defender_reward"],
                                    "attacker_reward": strongest_match["attacker_reward"]
                                }
                            }
                
                combined_analysis['cross_evaluation'] = {
                    'detailed_breakdown': detailed,
                    'metadata': all_results['cross_eval'].get('metadata', {}),
                    'best_matchup': best_matchup_info
                }
            except Exception as e:
                print(f"Error processing cross_eval: {e}")
                import traceback
                traceback.print_exc()
        
        if 'initial_defender' in all_results:
            try:
                _, _, analysis = analyze_initial_defender_results(all_results['initial_defender'])
                combined_analysis['initial_defender'] = analysis
            except Exception as e:
                print(f"Error processing initial_defender: {e}")
                import traceback
                traceback.print_exc()
        
        if 'initial_attacker' in all_results:
            try:
                _, _, analysis = analyze_initial_attacker_results(all_results['initial_attacker'])
                combined_analysis['initial_attacker'] = analysis
            except Exception as e:
                print(f"Error processing initial_attacker: {e}")
                import traceback
                traceback.print_exc()
        
        if combined_analysis:
            analysis_output_file = os.path.join(args.output_dir, "comprehensive_analysis.json")
            with open(analysis_output_file, 'w') as f:
                json.dump(combined_analysis, f, indent=2, default=str)
            print(f"✓ Saved comprehensive analysis to: {analysis_output_file}")
        
        # Final summary of best defender
        if 'cross_eval' in all_results and defender_frames:
            print(f"\n" + "🏆" + "="*68 + "🏆")
            print("FINAL RESULTS: BEST DEFENDER MODEL")
            print("="*70)
            
            # Find defender with highest relative exploitability (least exploitable)
            least_exploitable_idx = max(detailed_breakdown.keys(), 
                                      key=lambda x: detailed_breakdown[x].get("exploitability_score", -float("inf")))
            least_exploitable = detailed_breakdown[least_exploitable_idx]
            
            # Find defender with best worst case (highest score)
            best_worst_case_idx = max(detailed_breakdown.keys(), 
                                    key=lambda x: detailed_breakdown[x].get("worst_case_score", -float("inf")))
            best_worst_case = detailed_breakdown[best_worst_case_idx]
            
            print(f"🥇 BEST DEFENDER (Least Exploitable): {least_exploitable['defender_info']['frames_label']} frames")
            print(f"   Worst Case Score: {least_exploitable['worst_case_score']:.2f}")
            print(f"   Relative Exploitability: {least_exploitable['exploitability_score']:.2f}")
            print(f"   Average Reward: {least_exploitable['average_defender_reward']:.2f}")
            print(f"   → This defender has the BEST performance in the worst-case scenario against all attackers")
            
            if best_worst_case_idx != least_exploitable_idx:
                print(f"\n🥈 DEFENDER WITH BEST WORST CASE: {best_worst_case['defender_info']['frames_label']} frames")
                print(f"   Worst Case Score: {best_worst_case['worst_case_score']:.2f}")
                print(f"   Relative Exploitability: {best_worst_case['exploitability_score']:.2f}")
                print(f"   Average Reward: {best_worst_case['average_defender_reward']:.2f}")
                print(f"   → This is the benchmark for calculating relative exploitability")
            
            print("="*70)

        print(f"\n" + "="*70)
        print("ANALYSIS COMPLETE")
        print("="*70)
        print(f"Results saved to: {args.output_dir}")
        
    except FileNotFoundError as e:
        print(f"✗ File not found: {e}")
    except ValueError as e:
        print(f"✗ Data validation error: {e}")
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

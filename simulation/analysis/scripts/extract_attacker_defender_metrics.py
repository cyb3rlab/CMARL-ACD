#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator
import io
from PIL import Image
from typing import Dict, List, Tuple, Optional, Any
import re
import glob
from datetime import datetime

def extract_scalar_data_from_log(log_dir: str, tags_of_interest: List[str]) -> Dict[str, pd.DataFrame]:
    """
    Trích xuất dữ liệu scalar từ một thư mục TensorBoard log.
    
    Args:
        log_dir: Đường dẫn đến thư mục log
        tags_of_interest: Danh sách các tag cần trích xuất
        
    Returns:
        Dict[str, pd.DataFrame]: Dictionary chứa DataFrame cho mỗi tag
    """
    print(f"Đang trích xuất dữ liệu từ: {log_dir}")
    
    # Tạo event accumulator
    ea = event_accumulator.EventAccumulator(
        log_dir,
        size_guidance={
            event_accumulator.SCALARS: 0,  # Tải tất cả scalar
        }
    )
    ea.Reload()
    
    # Lấy danh sách các tag scalar có sẵn
    available_tags = ea.Tags()["scalars"]
    print(f"Các tag scalar có sẵn: {available_tags}")
    
    # Lọc các tag theo yêu cầu
    tags_to_extract = [tag for tag in available_tags if any(tag.endswith(t) for t in tags_of_interest)]
    
    if not tags_to_extract:
        print(f"Không tìm thấy tag phù hợp trong thư mục {log_dir}")
        return {}
    
    # Trích xuất dữ liệu cho mỗi tag
    data_dict = {}
    for tag in tags_to_extract:
        scalar_events = ea.Scalars(tag)
        steps = [event.step for event in scalar_events]
        values = [event.value for event in scalar_events]
        wall_times = [event.wall_time for event in scalar_events]
        
        # Tạo DataFrame
        df = pd.DataFrame({
            'step': steps,
            'value': values,
            'wall_time': wall_times,
            'tag': tag
        })
        
        data_dict[tag] = df
    
    return data_dict

def find_log_directories(base_dir: str) -> List[str]:
    """
    Tìm tất cả các thư mục chứa TensorBoard logs.
    
    Args:
        base_dir: Thư mục gốc để tìm kiếm
        
    Returns:
        List[str]: Danh sách các đường dẫn đến thư mục log
    """
    log_dirs = []
    
    # Tìm tất cả các thư mục chứa file event
    for root, dirs, files in os.walk(base_dir):
        if any(f.startswith("events.out.tfevents") for f in files):
            log_dirs.append(root)
    
    return log_dirs

def extract_timestamp_from_dir(dir_path: str) -> Tuple[str, Optional[datetime]]:
    """
    Trích xuất timestamp từ tên thư mục.
    
    Args:
        dir_path: Đường dẫn thư mục
        
    Returns:
        Tuple[str, Optional[datetime]]: Tên thư mục và timestamp (nếu có)
    """
    dir_name = os.path.basename(dir_path)
    
    # Tìm timestamp trong định dạng YYYYMMDD-HHMMSS
    match = re.search(r'(\d{8}-\d{6})', dir_name)
    if match:
        timestamp_str = match.group(1)
        try:
            timestamp = datetime.strptime(timestamp_str, '%Y%m%d-%H%M%S')
            return dir_name, timestamp
        except ValueError:
            pass
    
    return dir_name, None

def group_log_directories(log_dirs: List[str]) -> Dict[str, List[Tuple[str, datetime]]]:
    """
    Nhóm các thư mục log theo prefix và sắp xếp theo timestamp.
    
    Args:
        log_dirs: Danh sách các đường dẫn thư mục log
        
    Returns:
        Dict[str, List[Tuple[str, datetime]]]: Dictionary chứa các thư mục log được nhóm và sắp xếp
    """
    # Trích xuất prefix và timestamp từ tên thư mục
    dir_info = []
    for dir_path in log_dirs:
        dir_name, timestamp = extract_timestamp_from_dir(dir_path)
        
        # Trích xuất prefix (phần trước timestamp)
        prefix = dir_name
        if timestamp:
            match = re.search(r'(.+)_\d{8}-\d{6}', dir_name)
            if match:
                prefix = match.group(1)
        
        dir_info.append((dir_path, prefix, timestamp))
    
    # Nhóm các thư mục theo prefix
    grouped_dirs = {}
    for dir_path, prefix, timestamp in dir_info:
        if prefix not in grouped_dirs:
            grouped_dirs[prefix] = []
        
        if timestamp:
            grouped_dirs[prefix].append((dir_path, timestamp))
        else:
            # Nếu không có timestamp, đặt ở đầu danh sách
            grouped_dirs[prefix].append((dir_path, datetime.min))
    
    # Sắp xếp các thư mục trong mỗi nhóm theo timestamp
    for prefix, dirs in grouped_dirs.items():
        grouped_dirs[prefix] = sorted(dirs, key=lambda x: x[1])
    
    return grouped_dirs

def remove_outliers(df: pd.DataFrame, column: str = 'value', threshold: float = 3.0) -> pd.DataFrame:
    """
    Loại bỏ các outlier từ DataFrame dựa trên z-score.
    
    Args:
        df: DataFrame cần xử lý
        column: Tên cột cần kiểm tra outlier
        threshold: Ngưỡng z-score để xác định outlier
        
    Returns:
        pd.DataFrame: DataFrame đã loại bỏ outlier
    """
    if df.empty:
        return df
    
    # Tính z-score
    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
    
    # Lọc các giá trị không phải outlier
    return df[z_scores < threshold]

def merge_dataframes(dfs: List[pd.DataFrame], is_resume: bool = False, remove_outliers_flag: bool = True, max_step: Optional[int] = None) -> pd.DataFrame:
    """
    Gộp nhiều DataFrame lại với nhau.
    
    Args:
        dfs: Danh sách các DataFrame cần gộp
        is_resume: Nếu True, sẽ điều chỉnh step để nối tiếp nhau
        remove_outliers_flag: Nếu True, sẽ loại bỏ outlier trước khi gộp
        max_step: Giới hạn step tối đa để lấy dữ liệu, None nếu lấy tất cả
        
    Returns:
        pd.DataFrame: DataFrame đã được gộp
    """
    if not dfs:
        return pd.DataFrame()
    
    # Loại bỏ outlier nếu được yêu cầu
    if remove_outliers_flag:
        dfs = [remove_outliers(df) for df in dfs]
    
    if len(dfs) == 1:
        df = dfs[0]
        # Áp dụng giới hạn step nếu được chỉ định
        if max_step is not None:
            df = df[df['step'] <= max_step]
        return df
    
    if not is_resume:
        # Gộp đơn giản nếu không phải resume
        result_df = pd.concat(dfs, ignore_index=True)
        # Áp dụng giới hạn step nếu được chỉ định
        if max_step is not None:
            result_df = result_df[result_df['step'] <= max_step]
        return result_df
    
    # Nếu là resume, điều chỉnh step để nối tiếp nhau
    result_df = dfs[0].copy()
    
    for i in range(1, len(dfs)):
        df = dfs[i].copy()
        
        # Tìm step cuối cùng của DataFrame trước đó
        last_step = result_df['step'].max()
        
        # Tìm step đầu tiên của DataFrame hiện tại
        first_step = df['step'].min()
        
        # Điều chỉnh các step trong DataFrame hiện tại
        df['step'] = df['step'] - first_step + last_step + 1
        
        # Nối với kết quả
        result_df = pd.concat([result_df, df], ignore_index=True)
    
    # Áp dụng giới hạn step nếu được chỉ định
    if max_step is not None:
        result_df = result_df[result_df['step'] <= max_step]
    
    return result_df

def create_attacker_defender_plot(
    data_dict: Dict[str, pd.DataFrame],
    output_path: str,
    title: str = "Attacker vs Defender Returns",
    figsize: Tuple[int, int] = (16, 12)
) -> None:
    """
    Tạo biểu đồ so sánh giữa attacker và defender.
    
    Args:
        data_dict: Dictionary chứa DataFrame cho mỗi tag
        output_path: Đường dẫn để lưu biểu đồ
        title: Tiêu đề của biểu đồ
        figsize: Kích thước của figure
    """
    # Tìm các tag attacker và defender
    attacker_tag = next((tag for tag in data_dict.keys() if 'Attacker' in tag), None)
    defender_tag = next((tag for tag in data_dict.keys() if 'Defender' in tag), None)
    
    if not attacker_tag or not defender_tag:
        print("Không tìm thấy dữ liệu attacker hoặc defender")
        return
    
    attacker_df = data_dict[attacker_tag]
    defender_df = data_dict[defender_tag]
    
    # Tạo figure và tăng kích thước font chữ mặc định
    plt.rcParams.update({'font.size': 28})
    fig, ax = plt.subplots(figsize=figsize)
    
    # Vẽ đường cho attacker và defender
    ax.plot(attacker_df['step'], attacker_df['value'], label='Attacker', color='red', linewidth=5)
    ax.plot(defender_df['step'], defender_df['value'], label='Defender', color='blue', linewidth=5)
    
    # Thêm tiêu đề và nhãn với font size lớn hơn
    ax.set_title(title, fontsize=36)
    ax.set_xlabel("Step (x100K)", fontsize=32)
    ax.set_ylabel("Return", fontsize=32)
    ax.legend(fontsize=30, loc='best')
    ax.grid(True, linewidth=1.5)
    
    # Tăng kích thước font chữ cho các tick label
    ax.tick_params(axis='both', which='major', labelsize=28, width=2, length=10)
    
    # Định dạng trục x để hiển thị số đơn vị (1, 2, 3, ...) thay vì số lớn (100000, 200000, ...)
    def format_x_ticks(x, pos):
        return '{:.1f}'.format(x / 100000)
    
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_x_ticks))
    
    # Làm đậm các đường trục
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)
    
    # Điều chỉnh padding để tránh cắt nhãn
    plt.tight_layout(pad=3.0)
    
    # Lưu biểu đồ
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    
    print(f"Đã lưu biểu đồ: {output_path}")

def save_combined_data_to_csv(data_dict: Dict[str, pd.DataFrame], output_path: str) -> None:
    """
    Lưu dữ liệu đã gộp vào file CSV.
    
    Args:
        data_dict: Dictionary chứa DataFrame cho mỗi tag
        output_path: Đường dẫn để lưu file CSV
    """
    # Gộp tất cả DataFrame lại với nhau
    all_data = pd.concat(list(data_dict.values()), ignore_index=True)
    
    # Tạo thư mục nếu chưa tồn tại
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Lưu vào file CSV
    all_data.to_csv(output_path, index=False)
    
    print(f"Đã lưu dữ liệu vào: {output_path}")

def fig_to_numpy(fig):
    """Chuyển đổi matplotlib figure thành numpy array."""
    with io.BytesIO() as buf:
        fig.savefig(buf, format='png')
        buf.seek(0)
        img = Image.open(buf)
        return np.array(img)

def save_image_to_tensorboard(
    data_dict: Dict[str, pd.DataFrame],
    log_dir: str,
    tag: str = "attacker_defender_comparison"
) -> None:
    """
    Lưu biểu đồ so sánh attacker và defender vào TensorBoard.
    
    Args:
        data_dict: Dictionary chứa DataFrame cho mỗi tag
        log_dir: Đường dẫn để lưu TensorBoard logs
        tag: Tag cho ảnh trong TensorBoard
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("Không thể import SummaryWriter từ torch.utils.tensorboard. Bỏ qua việc lưu ảnh vào TensorBoard.")
        return
    
    # Tìm các tag attacker và defender
    attacker_tag = next((tag for tag in data_dict.keys() if 'Attacker' in tag), None)
    defender_tag = next((tag for tag in data_dict.keys() if 'Defender' in tag), None)
    
    if not attacker_tag or not defender_tag:
        print("Không tìm thấy dữ liệu attacker hoặc defender")
        return
    
    attacker_df = data_dict[attacker_tag]
    defender_df = data_dict[defender_tag]
    
    # Tạo thư mục log nếu chưa tồn tại
    os.makedirs(log_dir, exist_ok=True)
    
    # Tạo SummaryWriter
    writer = SummaryWriter(log_dir=log_dir)
    
    # Tăng kích thước font chữ mặc định
    plt.rcParams.update({'font.size': 28})
    
    # Tạo figure
    fig, ax = plt.subplots(figsize=(16, 12))
    
    # Vẽ đường cho attacker và defender
    ax.plot(attacker_df['step'], attacker_df['value'], label='Attacker', color='red', linewidth=5)
    ax.plot(defender_df['step'], defender_df['value'], label='Defender', color='blue', linewidth=5)
    
    # Thêm tiêu đề và nhãn với font size lớn hơn
    ax.set_title("Attacker vs Defender Returns", fontsize=36)
    ax.set_xlabel("Step (x100K)", fontsize=32)
    ax.set_ylabel("Return", fontsize=32)
    ax.legend(fontsize=30, loc='best')
    ax.grid(True, linewidth=1.5)
    
    # Tăng kích thước font chữ cho các tick label
    ax.tick_params(axis='both', which='major', labelsize=28, width=2, length=10)
    
    # Định dạng trục x để hiển thị số đơn vị (1, 2, 3, ...) thay vì số lớn (100000, 200000, ...)
    def format_x_ticks(x, pos):
        return '{:.1f}'.format(x / 100000)
    
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_x_ticks))
    
    # Làm đậm các đường trục
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)
    
    # Điều chỉnh padding để tránh cắt nhãn
    plt.tight_layout(pad=3.0)
    
    # Chuyển đổi figure thành numpy array
    img_np = fig_to_numpy(fig)
    plt.close(fig)
    
    # Lưu ảnh vào TensorBoard
    writer.add_image(tag, img_np, 0, dataformats='HWC')
    
    # Lưu dữ liệu scalar vào TensorBoard
    for step, (attacker_value, defender_value) in enumerate(zip(attacker_df['value'], defender_df['value'])):
        step_value = attacker_df['step'].iloc[step]
        writer.add_scalar('Returns/Attacker', attacker_value, step_value)
        writer.add_scalar('Returns/Defender', defender_value, step_value)
    
    # Đóng SummaryWriter
    writer.close()
    
    print(f"Đã lưu ảnh và dữ liệu vào TensorBoard: {log_dir}")

def main():
    parser = argparse.ArgumentParser(description="Trích xuất và vẽ biểu đồ dữ liệu attacker và defender từ TensorBoard logs")
    parser.add_argument("--log_dir", type=str, default="./maskable_mappo_nasim_tensorboard_40_10_senarior2_3_million_MAPPO_improve_decoy", help="Đường dẫn đến thư mục TensorBoard logs")
    parser.add_argument("--output_dir", type=str, default="./extracted_attacker_defender_data", help="Đường dẫn đến thư mục lưu kết quả")
    parser.add_argument("--tags", type=str, nargs='+', default=["AvgAttackerReturn", "AvgDefenderReturn"], help="Danh sách các tag cần trích xuất")
    parser.add_argument("--save_tensorboard", action="store_true", help="Lưu ảnh và dữ liệu vào TensorBoard")
    parser.add_argument("--tensorboard_dir", type=str, default="./attacker_defender_tensorboard", help="Đường dẫn đến thư mục lưu TensorBoard logs")
    parser.add_argument("--remove_outliers", action="store_true", help="Loại bỏ các outlier từ dữ liệu")
    parser.add_argument("--outlier_threshold", type=float, default=3.0, help="Ngưỡng z-score để xác định outlier")
    parser.add_argument("--max_step", type=int, default=None, help="Giới hạn step tối đa để lấy dữ liệu, mặc định là lấy tất cả")
    
    args = parser.parse_args()
    
    # Tìm tất cả các thư mục chứa TensorBoard logs
    log_dirs = find_log_directories(args.log_dir)
    
    if not log_dirs:
        print(f"Không tìm thấy TensorBoard logs trong thư mục {args.log_dir}")
        return
    
    print(f"Tìm thấy {len(log_dirs)} thư mục log.")
    
    # Nhóm các thư mục log theo prefix và sắp xếp theo timestamp
    grouped_dirs = group_log_directories(log_dirs)
    
    # Xử lý từng nhóm thư mục
    for prefix, dirs_with_timestamps in grouped_dirs.items():
        print(f"\nXử lý nhóm thư mục: {prefix}")
        
        # Lấy danh sách các thư mục đã sắp xếp theo timestamp
        sorted_dirs = [d[0] for d in dirs_with_timestamps]
        
        # Trích xuất dữ liệu từ mỗi thư mục
        all_data_dicts = []
        for log_dir in sorted_dirs:
            data_dict = extract_scalar_data_from_log(log_dir, args.tags)
            if data_dict:
                all_data_dicts.append(data_dict)
        
        if not all_data_dicts:
            print(f"Không tìm thấy dữ liệu trong nhóm thư mục {prefix}")
            continue
        
        # Gộp dữ liệu từ các thư mục
        merged_data_dict = {}
        for tag in all_data_dicts[0].keys():
            tag_dfs = [data_dict[tag] for data_dict in all_data_dicts if tag in data_dict]
            
            # Kiểm tra xem có phải là thư mục resume hay không
            is_resume = any("resume" in os.path.basename(d[0]) for d in dirs_with_timestamps)
            
            merged_df = merge_dataframes(tag_dfs, is_resume, args.remove_outliers, args.max_step)
            merged_data_dict[tag] = merged_df
        
        # Tạo biểu đồ so sánh attacker và defender
        output_path = os.path.join(args.output_dir, f"{prefix}_attacker_defender_comparison.png")
        create_attacker_defender_plot(merged_data_dict, output_path)
        
        # Lưu dữ liệu đã gộp vào file CSV
        csv_output_path = os.path.join(args.output_dir, f"{prefix}_attacker_defender_data.csv")
        save_combined_data_to_csv(merged_data_dict, csv_output_path)
        
        # Lưu ảnh và dữ liệu vào TensorBoard nếu được yêu cầu
        if args.save_tensorboard:
            tensorboard_log_dir = os.path.join(args.tensorboard_dir, prefix)
            save_image_to_tensorboard(merged_data_dict, tensorboard_log_dir)
    
    print("\nHoàn tất trích xuất và vẽ biểu đồ dữ liệu attacker và defender.")

if __name__ == "__main__":
    main() 
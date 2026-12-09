from typing import Dict, List, Tuple
from opentslm.time_series_datasets.QADataset import QADataset
from datasets import Dataset
from opentslm.time_series_datasets.m4.m4_loader import load_all_m4_data
import torch
from opentslm.prompt.text_time_series_prompt import TextTimeSeriesPrompt
import pandas as pd
import json

TEST_FRAC = 0.1
VAL_FRAC = 0.1
HORIZON = 2          # number of future points to predict
MIN_CONTEXT = 20     # drop series shorter than MIN_CONTEXT + HORIZON
MAX_TS_LENGTH = 512 # e.g. 1000 for a small prototype; None = use all
EOS_TOKEN = ""       # filled later from model.get_eos_token() when training


def create_combined_dataset(
    data_dict: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]],
    seed: int = 42
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Create train/val/test splits from combined data across all frequencies.
    Copied from m4_loader.py create_combined_dataset function
    """
    all_samples = []
    
    for frequency, (series_df, captions_df) in data_dict.items():
        # Merge series and captions data
        merged_df = series_df.merge(captions_df, on='id', how='inner')
        
        # Convert to list of dictionaries
        for _, row in merged_df.iterrows():
            # Parse the series string to list of floats
            try:
                series_str = row['series']
                if isinstance(series_str, str):
                    series_list = json.loads(series_str)
                    
                else:
                    series_list = series_str
                
                if len(series_list) > MAX_TS_LENGTH:
                        series_list = series_list[:MAX_TS_LENGTH]
                
                ### ADDED FILTERING TO ONLY INCLUDE SERIES LONGER 
                #### THAN MIN_CONTEXT + HORIZON
                L = len(series_list)
                if L > MIN_CONTEXT + HORIZON:
                    sample = {
                        'task': 'forecasting',
                        'id': row['id'],
                        'series': series_list,
                        'context': series_list[:L-HORIZON],
                        'future': series_list[L-HORIZON:],
                    }
                    all_samples.append(sample)
                else:
                    #print(f"Skipping series {row['id']} because it is too short")
                    continue
            except Exception as e:
                print(f"Warning: Could not parse series for {row['id']}: {e}")
                continue
    
    # Create dataset
    full_dataset = Dataset.from_list(all_samples)
    
    # Split into train/val/test
    train_val, test = full_dataset.train_test_split(
        test_size=TEST_FRAC, seed=seed
    ).values()
    
    val_frac_adj = VAL_FRAC / (1.0 - TEST_FRAC)
    train, val = train_val.train_test_split(
        test_size=val_frac_adj, seed=seed + 1
    ).values()
    
    print(f"Dataset splits - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    
    return train, val, test



class ForecastingDataset(QADataset):
    """
    Forecasting dataset for time series forecasting. M4 pipelie resused (M4QAdataset.py)
    """

    def _load_splits(self) -> Tuple[Dataset, Dataset, Dataset]:
        """
        Load and split the dataset into train/validation/test sets.
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        # Load all M4 data across frequencies
        data_dict = load_all_m4_data()
        # Create combined dataset with splits
        train, val, test = create_combined_dataset(data_dict, seed=42) 

        return train, val, test

    def _get_answer(self, row) -> str:
        """
        Get the future points as the answer.
        Args:
            row: Dataset row containing future points data
        Returns:
            The future points string
        """
        ### Convert future points to string
        return " ".join(f"{x:.4f}" for x in row['future'])

    def _get_pre_prompt(self, row) -> str:
        """
        Get the pre-prompt asking to check the data.
        Args:
            row: Dataset row
        Returns:
            Question string asking to examine the time series
        """
        return "You are an expert in time series analysis."

    def _get_post_prompt(self, row) -> str:
        """
        Get the post-prompt asking for a detailed caption.
        Post-prompt string asking for forecasting the next {HORIZON} points
        """
        return f"Forecast the next {HORIZON} points of the time series. Reply with {HORIZON} space-separated numbers."

    def _get_text_time_series_prompt_list(self, row) -> List[TextTimeSeriesPrompt]:
        """
        Create text-time series prompts from the data.
        Args:
            row: Dataset row containing series data
        Returns:
            List of TextTimeSeriesPrompt objects with the time series
        """
        series = row['context'] #instead of series, use context because we are forecasting the future points
        # Convert series to tensor and normalize
        if isinstance(series, list):
            series_tensor = torch.tensor(series, dtype=torch.float32)
        else:
            series_tensor = series
        # Normalize the series
        mean = series_tensor.mean()
        std = series_tensor.std()
        if std > 0:
            normalized_series = (series_tensor - mean) / std
        else:
            normalized_series = series_tensor - mean
        # Create the prompt with mean and std information
        text_prompt = f"This is the time series, it has mean {mean:.4f} and std {std:.4f}:"
        return [TextTimeSeriesPrompt(text_prompt, normalized_series.tolist())]
    
    def _format_sample(self, row):
        """Override to preserve the time series ID."""
        # Get the base formatted sample
        base_sample = super()._format_sample(row)
        # Add the task to the sample for the RL part 
        base_sample['task'] = 'forecast'
        # Add the ID if it exists in the original row
        if 'id' in row:
            base_sample['id'] = row['id']
        # Add the future points if it exists in the original row
        if 'future' in row:
            base_sample['future'] = row['future']
        return base_sample


if __name__ == "__main__":
    ds = ForecastingDataset(split="train", EOS_TOKEN="")
    #print(ds[0].keys())

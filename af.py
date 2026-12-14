import pandas as pd
from pathlib import Path

from src.utils import *
from src.preprocessing import *
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings('ignore')

ROOT_DIR = Path(__file__).resolve().parent.parent
config_path = ROOT_DIR / "configs" / "configs.yaml"

def main():

    setup_logger(log_file="logs/train.log")
    logger.info("Training pipeline started.")

    logger.info("Loading configurations...")
    cfg  = load_config(config_path)

    train_cache = prepare_and_cache_subjects(train_subjects,
                                              cfg['paths']['cache_train'],
                                              cfg['data']['pixel_spacing'][:-1])

    train_subjects_dataset[0]
if __name__ == "__main__":
    main()  

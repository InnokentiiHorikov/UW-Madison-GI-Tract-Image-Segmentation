import pandas as pd
from pathlib import Path

from utils import *
from preprocessing import *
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

    
    if not Path(cfg["paths"]["preprocessed_train_parquet"]).exists():
        logger.info("Starting data preprocessing...")
        raw_data = pd.read_csv(cfg["paths"]["raw_csv"])
        data = preprocessing_dataset(raw_data,
                                     cfg["paths"]["train_images_dir"],
                                     cfg["paths"]["preprocessed_train_parquet"])

    else:
        logger.info("Reading data...")
        data = pd.read_parquet(cfg["paths"]["preprocessed_train_parquet"])

    logger.info("Splitting data into the train and test sets...")

    cases = data.case.unique()
    cases_train, cases_test = train_test_split(
                               cases, test_size=cfg['test_size'],
                               random_state=cfg['seed'])

    train_set, test_set = data[data['case'].isin(cases_train)].reset_index(drop=True), \
                         data[data['case'].isin(cases_test)].reset_index(drop=True)

    logger.info("Saving the train set into in NIfTI format...")
    
    tensor_to_gz(train_set, cfg['paths']['preprocessed_train_dir'],
                 cfg['data']['pixel_spacing'])

    logger.info("Saving the test set into in NIfTI format...")
    
    tensor_to_gz(test_set, cfg['paths']['preprocessed_train_dir'],
                 cfg['data']['pixel_spacing']) 

if __name__ == "__main__":
    main()  


  

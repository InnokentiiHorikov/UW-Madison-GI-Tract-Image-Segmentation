import pandas as pd
from pathlib import Path

from src.utils import *
from src.preprocessing import *
from src.patchloader import *
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings('ignore')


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
    
    tensor_to_gz(train_set, cfg['paths']['preprocessed_train_dir'])

    logger.info("Saving the test set into in NIfTI format...")
    
    tensor_to_gz(test_set, cfg['paths']['preprocessed_train_dir'])

    logger.info("Reading NIfTI files...")
    

    train_subjects = getting_tio_subjects(cfg['paths']['preprocessed_train_dir'])
    test_subjects = getting_tio_subjects(cfg['paths']['preprocessed_test_dir'])

    logger.info("Preparing cache files...")
    train_cache = prepare_and_cache_subjects(train_subjects,
                                              cfg['paths']['cache_full_train'],
                                              cfg['paths']['cache_low_train'],
                                              cfg['data']['full_pixel_spacing'][:-1],
                                              cfg['data']['low_pixel_spacing'][:-1] )
    test_cache = prepare_and_cache_subjects(test_subjects,
                                              cfg['paths']['cache_full_test'],
                                              cfg['paths']['cache_low_test'],
                                              cfg['data']['full_pixel_spacing'][:-1],
                                              cfg['data']['low_pixel_spacing'][:-1])

if __name__ == "__main__":
    main()  


  

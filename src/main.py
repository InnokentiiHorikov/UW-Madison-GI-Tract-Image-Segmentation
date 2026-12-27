import pandas as pd
from pathlib import Path

from src.utils import *
from src.preprocessing import *
from src.patchloader import *
from src.loss import CombinedDeepSupervisionLoss
from src.nnUNet3D import UNet, init_weights
from src.inference import inference 

from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchmetrics.segmentation import GeneralizedDiceScore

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

    
    train_full_cache, train_low_cache = prepare_and_cache_subjects(train_subjects,
                                              cfg['paths']['cache_full_train'],
                                              cfg['paths']['cache_low_train'],
                                              cfg['data']['full_pixel_spacing'][:-1],
                                              cfg['data']['low_pixel_spacing'][:-1] )
    train_full_cache, test_low_cache = prepare_and_cache_subjects(test_subjects,
                                              cfg['paths']['cache_full_test'],
                                              cfg['paths']['cache_low_test'],
                                              cfg['data']['full_pixel_spacing'][:-1],
                                              cfg['data']['low_pixel_spacing'][:-1])
    
    gds = GeneralizedDiceScore(**cfg['metrics'])
    dev_1, dev_2 = get_devices()
    Path(cfg['paths']['model']).mkdir(parents=True, exist_ok=True)

    
    logger.info("Training first model...")

    
    train_loader_1 =  build_train_loader(train_low_cache, cfg['data']['label_medians'], 
                                         cfg['train_first_model']['patch_size'],
                                          samples_per_volume=4,
                                         max_queue_length=32,
                                           num_workers = 4)
    
    test_loader_1 = DataLoader(CachedSubjectsDataset(test_low_cache), 
                               batch_size = None,  num_workers=2, pin_memory=False)
    UNet_1 = UNet(cfg['model_1'])
    UNet_1.apply(init_weights)
    loss_1 = CombinedDeepSupervisionLoss(**cfg['loss'])
    
    train_cascade_mvp(UNet_1, loss_1, 
                  cfg['optimizer'], cfg['scheduler'],
                  train_loader_1, test_loader_1, gds, dev_1,
                  **cfg['train_first_model'])
    
    logger.info("Training second model...")
    
    to_concat_train = inference(UNet_1, train_low_cache)
    to_concat_test = inference(UNet_1,  test_low_cache)

    train_loader_2 =  build_train_loader(train_full_cache, cfg['data']['label_medians'], cfg['train_second_model']['patch_size'],
                                       samples_per_volume=4, max_queue_length=32, 
                                         first_stage_results = to_concat_train, num_workers = 4)

    test_loader_2 = DataLoader(CachedSubjectsDataset(test_full_cache, first_stage_results = to_concat_test), 
                               batch_size = None,  num_workers=2, pin_memory=False)

    UNet_2 = UNet(cfg['model_2'])
    UNet_2.apply(init_weights)
    loss_2 = CombinedDeepSupervisionLoss(**cfg['loss'])
    
    train_cascade_mvp(UNet_2, loss_2, 
                  cfg['optimizer'], cfg['scheduler'],
                  train_loader_2, test_loader_2, gds, dev_2,
                  **cfg['train_second_model'])


if __name__ == "__main__":
    main()  


  

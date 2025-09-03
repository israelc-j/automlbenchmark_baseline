import logging
import os
import sys
import tempfile as tmp
from typing import Union
import numpy as np
import pandas as pd

# Set environment variables for thread control
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["JOBLIB_TEMP_FOLDER"] = tmp.gettempdir()

# Configure logging
log = logging.getLogger(__name__)

# Import required modules
from autogluon.core.data import LabelCleaner
from autogluon.features.generators import AutoMLPipelineFeatureGenerator
from autogluon.tabular.models.lr.lr_model import LinearModel
from frameworks.shared.callee import call_run, result, output_subdir, measure_inference_times
from frameworks.shared.utils import Timer

def run(dataset, config):
    log.info("\n**** TabArena ****")
    
    is_classification = config.type == "classification"
    
    # Preprocess data
    log.info("Preprocessing data with AutoMLPipelineFeatureGenerator")
    feature_generator = AutoMLPipelineFeatureGenerator()
    label_cleaner = LabelCleaner.construct(problem_type=config.type, y=dataset.train.y)
    
    X_train = feature_generator.fit_transform(dataset.train.X, dataset.train.y)
    y_train = label_cleaner.transform(dataset.train.y)
    
    X_test = feature_generator.transform(dataset.test.X)
    
    # Import selected model (default to RealMLPModel)
    # model_class = config.framework_params.get('model', 'RealMLPModel')
    # model_path = config.framework_params.get('model_path', 
    #    'tabrepo.benchmark.models.ag.realmlp.realmlp_model')
    
    # log.info(f"Using model: {model_class}")
    
    # model_module = __import__(model_path, fromlist=[model_class])
    # model_class = getattr(model_module, model_class)
    
    # Initialize model
    model_params = {k: v for k, v in config.framework_params.items() 
                    if k not in ['model', 'model_path']}
    
    
    model = LinearModel(**model_params)
    
    # Training
    log.info("Training model...")
    with Timer() as training:
        model.fit(X=X_train, y=y_train)
    log.info(f"Finished fit in {training.duration:.2f}s.")
    
    # Prediction
    def predict_fn(X):
        if is_classification:
            return model.predict_proba(X)
        return model.predict(X)
    
    inference_times = {}
    if config.measure_inference_time:
        log.info("Measuring inference time...")
        
        def infer(data: Union[str, pd.DataFrame]):
            X = pd.read_parquet(data) if isinstance(data, str) else data
            return predict_fn(X)
            
        inference_times["file"] = measure_inference_times(
            infer, dataset.inference_subsample_files)
        inference_times["df"] = measure_inference_times(
            infer, [(1, dataset.test.X.sample(1, random_state=i)) for i in range(100)])
    
    # Final prediction
    log.info("Predicting on test set...")
    with Timer() as predict:
        predictions = predict_fn(X_test)
        if is_classification:
            pred_labels = predictions.argmax(axis=1)
        else:
            pred_labels = predictions
    
    log.info(f"Finished prediction in {predict.duration:.2f}s.")
    
    # Process results
    probabilities = predictions if is_classification else None
    truth = label_cleaner.transform(dataset.test.y)
    
    # For classification: convert probabilities to match dataset class labels
    if is_classification:
        prob_columns = [label_cleaner.inverse_transform([i])[0] 
                        for i in range(predictions.shape[1])]
        probabilities = pd.DataFrame(
            predictions, 
            columns=prob_columns
        )[dataset.class_labels].values  # Reorder to match dataset.class_labels
    
    return result(
        output_file=config.output_predictions_file,
        predictions=label_cleaner.inverse_transform(pred_labels),
        probabilities=probabilities,
        truth=truth,
        target_is_encoded=False,
        models_count=1,
        training_duration=training.duration,
        predict_duration=predict.duration,
        inference_times=inference_times,
    )

if __name__ == "__main__":
    call_run(run)

import logging

import numpy as np
import pandas as pd
from sklearn import model_selection
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

log = logging.getLogger(__name__)


def random_forest(X_test, X_train, y_test, y_train):
    # todo move model settings to config
    rf_classifier = RandomForestClassifier(class_weight="balanced", random_state=7)
    param_grid = {
        "n_estimators": [50, 100],
        "min_samples_split": [2, 4],
        "min_samples_leaf": [1, 2],
        "max_depth": [5, 10],
    }
    grid_obj = GridSearchCV(
        rf_classifier,
        return_train_score=True,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=10,
    )
    log.info("Fitting the model")
    grid_fit = grid_obj.fit(X_train, y_train)
    rf_opt = grid_fit.best_estimator_
    log.info("=" * 20)
    log.info("best params: " + str(grid_obj.best_estimator_))
    log.info("best params: " + str(grid_obj.best_params_))
    log.info("best score:", grid_obj.best_score_)
    log.info("=" * 20)
    importances = rf_opt.feature_importances_
    # Sort feature importances in descending order
    indices = np.argsort(importances)[::-1]
    # Rearrange feature names so they match the sorted feature importances
    names = [X_train.columns[i] for i in indices]
    log.info(names)
    importances = rf_opt.feature_importances_
    df_param_coeff = pd.DataFrame(columns=["Feature", "Coefficient"])
    for i in range(44):
        feat = X_train.columns[i]
        coeff = importances[i]
        df_param_coeff.loc[i] = (feat, coeff)
    df_param_coeff.sort_values(by="Coefficient", ascending=False, inplace=True)
    df_param_coeff = df_param_coeff.reset_index(drop=True)
    log.info(df_param_coeff.head(10))
    log.info(
        "Accuracy of RandomForest Regression Classifier on test set: {:.2f}".format(
            rf_opt.score(X_test, y_test) * 100
        )
    )
    # Classification report for the optimised RF Regression
    rf_opt.fit(X_train, y_train)
    log.info(classification_report(y_test, rf_opt.predict(X_test)))
    rf_opt.fit(X_train, y_train)  # fit optimised model to the training data
    probs = rf_opt.predict_proba(X_test)  # predict probabilities
    # we will only keep probabilities associated with the employee leaving
    probs = probs[:, 1]
    # calculate AUC score using test dataset
    rf_opt_roc_auc = roc_auc_score(y_test, probs)
    log.info("AUC score: %.3f" % rf_opt_roc_auc)


def logistic_regression(X_test, X_train, y_test, y_train):
    # todo move model settings to config
    kfold = model_selection.KFold(n_splits=10, random_state=None)
    modelCV = LogisticRegression(
        solver="liblinear", class_weight="balanced", random_state=None
    )
    scoring = "roc_auc"
    results = model_selection.cross_val_score(
        modelCV, X_train, y_train, cv=kfold, scoring=scoring
    )
    log.info("AUC score (STD): {:.2f} ({:.2f})".format(results.mean(), results.std()))
    log.info("hyper-parameter list to fine-tune")
    param_grid = {"C": np.arange(1e-03, 2, 0.01)}
    log_gs = GridSearchCV(
        LogisticRegression(
            solver="liblinear",  # setting GridSearchCV
            class_weight="balanced",
            random_state=None,
        ),
        return_train_score=True,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=10,
    )
    log_grid = log_gs.fit(X_train, y_train)
    log_opt = log_grid.best_estimator_
    results = log_gs.cv_results_
    log.info("=" * 20)
    log.info("best params: " + str(log_gs.best_estimator_))
    log.info("best params: " + str(log_gs.best_params_))
    log.info("best score:", log_gs.best_score_)
    log.info("=" * 20)
    log.info(
        "Accuracy of Logistic Regression Classifier on test set: {:.2f}".format(
            log_opt.score(X_test, y_test) * 100
        )
    )
    # Classification report for the optimised Log Regression
    log_opt.fit(X_train, y_train)
    log.info(classification_report(y_test, log_opt.predict(X_test)))
    log_opt.fit(X_train, y_train)  # fit optimised model to the training data
    probs = log_opt.predict_proba(X_test)  # predict probabilities
    # we will only keep probabilities associated with the employee leaving
    probs = probs[:, 1]
    # calculate AUC score using test dataset
    logit_roc_auc = roc_auc_score(y_test, probs)

    return log_opt, logit_roc_auc


def selection_of_algorithms(X_train, y_train):
    # todo move model settings to config
    """selection of algorithms to consider and set performance measure"""
    models = []
    models.append(
        (
            "Logistic Regression",
            LogisticRegression(
                solver="liblinear", random_state=7, class_weight="balanced"
            ),
        )
    )
    models.append(
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=7))
    )
    models.append(("SVM", SVC(gamma="auto", random_state=7)))
    models.append(("KNN", KNeighborsClassifier()))
    models.append(("Decision Tree Classifier", DecisionTreeClassifier(random_state=7)))
    models.append(("Gaussian NB", GaussianNB()))
    acc_results = []
    auc_results = []
    names = []
    # set table to table to populate with performance results
    col = ["Algorithm", "ROC AUC Mean", "ROC AUC STD", "Accuracy Mean", "Accuracy STD"]
    df_results = pd.DataFrame(columns=col)

    # evaluate each model using cross-validation

    for i, (name, model) in enumerate(models):
        kfold = model_selection.KFold(n_splits=10)  # 10-fold cross-validation

        cv_acc_results = model_selection.cross_val_score(  # accuracy scoring
            model, X_train, y_train, cv=kfold, scoring="accuracy"
        )

        cv_auc_results = model_selection.cross_val_score(  # roc_auc scoring
            model, X_train, y_train, cv=kfold, scoring="roc_auc"
        )

        acc_results.append(cv_acc_results)
        auc_results.append(cv_auc_results)
        names.append(name)
        df_results.loc[i] = [
            name,
            round(cv_auc_results.mean() * 100, 2),
            round(cv_auc_results.std() * 100, 2),
            round(cv_acc_results.mean() * 100, 2),
            round(cv_acc_results.std() * 100, 2),
        ]

    df_results.sort_values(by=["ROC AUC Mean"], ascending=False)
    log.info(df_results)

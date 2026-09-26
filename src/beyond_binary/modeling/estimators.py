from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

ESTIMATORS = {
    "LogReg": lambda: LogisticRegression(max_iter=1000),
    "SVM": lambda: SVC(),
    "XGBoost": lambda: XGBClassifier(),
    "Ridge": lambda: Ridge(),
    "SVR": lambda: SVR(),
    "XGBRegressor": lambda: XGBRegressor(),
}


def build_estimator(name):
    return ESTIMATORS[name]()

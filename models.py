"""Model factories shared by train.py and curves.py."""
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

SEED = 0
GB_PARAMS = dict(n_estimators=200, learning_rate=0.05, max_depth=2, subsample=0.7, random_state=SEED)


def lr():   return LogisticRegression(max_iter=1000)
def rf():   return RandomForestClassifier(n_estimators=150, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
def gb():   return GradientBoostingClassifier(**GB_PARAMS)
def ada():  return AdaBoostClassifier(n_estimators=100, random_state=SEED)


def stack():
    """RF + GB + LR stack. Keep KFold unshuffled (shuffling leaks future runs); n_jobs=1 because rf() is parallel."""
    return StackingClassifier(
        estimators=[("bag_rf", rf()), ("boost_gb", gb()), ("lr", lr())],
        final_estimator=lr(), cv=KFold(3), n_jobs=1)


# keys are display names (curves.py matches on them)
STACK_NAME = "Stacking ensemble (RF+GB+LR)"
CANDIDATES = {"Bagging (Random Forest)": rf, "Boosting (AdaBoost)": ada,
              "Boosting (Gradient)": gb, STACK_NAME: stack}

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


class RFE_class():

    # =========================
    # RFE Feature Selection
    # =========================
    @staticmethod
    def rfeFeature(indep_X, dep_Y, n):

        rfelist = []
        selected_features = []

        models = [
            LogisticRegression(max_iter=5000, solver='liblinear'),
            SVC(kernel='linear'),
            RandomForestClassifier(n_estimators=10, random_state=0),
            DecisionTreeClassifier(random_state=0)
        ]

        for model in models:

            rfe = RFE(estimator=model, n_features_to_select=n)

            X_rfe = rfe.fit_transform(indep_X, dep_Y)

            rfelist.append(X_rfe)

            features = indep_X.columns[rfe.support_]
            selected_features.append(features)

        return rfelist, selected_features

    # =========================
    # Train Test Split + Scaling
    # =========================
    @staticmethod
    def split_scaler(indep_X, dep_Y):

        X_train, X_test, y_train, y_test = train_test_split(
            indep_X,
            dep_Y,
            test_size=0.25,
            random_state=0
        )

        sc = StandardScaler()

        X_train = sc.fit_transform(X_train)
        X_test = sc.transform(X_test)

        return X_train, X_test, y_train, y_test

    # =========================
    # Prediction Metrics
    # =========================
    @staticmethod
    def cm_prediction(classifier, X_test, y_test):

        y_pred = classifier.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)

        return accuracy, report, cm

    # =========================
    # Logistic Regression
    # =========================
    @staticmethod
    def logistic(X_train, y_train, X_test, y_test):

        classifier = LogisticRegression(
            random_state=0,
            max_iter=5000,
            solver='liblinear'
        )

        classifier.fit(X_train, y_train)

        accuracy, report, cm = RFE_class.cm_prediction(
            classifier,
            X_test,
            y_test
        )

        return accuracy

    # =========================
    # SVM Linear
    # =========================
    @staticmethod
    def svm_linear(X_train, y_train, X_test, y_test):

        classifier = SVC(kernel='linear', random_state=0)

        classifier.fit(X_train, y_train)

        accuracy, report, cm = RFE_class.cm_prediction(
            classifier,
            X_test,
            y_test
        )

        return accuracy

    # =========================
    # SVM RBF
    # =========================
    @staticmethod
    def svm_NL(X_train, y_train, X_test, y_test):

        classifier = SVC(kernel='rbf', random_state=0)

        classifier.fit(X_train, y_train)

        accuracy, report, cm = RFE_class.cm_prediction(
            classifier,
            X_test,
            y_test
        )

        return accuracy

    # =========================
    # Naive Bayes
    # =========================
    @staticmethod
    def Navie(X_train, y_train, X_test, y_test):

        classifier = GaussianNB()

        classifier.fit(X_train, y_train)

        accuracy, report, cm = RFE_class.cm_prediction(
            classifier,
            X_test,
            y_test
        )

        return accuracy

    # =========================
    # KNN
    # =========================
    @staticmethod
    def knn(X_train, y_train, X_test, y_test):

        classifier = KNeighborsClassifier(
            n_neighbors=5,
            metric='minkowski',
            p=2
        )

        classifier.fit(X_train, y_train)

        accuracy, report, cm = RFE_class.cm_prediction(
            classifier,
            X_test,
            y_test
        )

        return accuracy

    # =========================
    # Decision Tree
    # =========================
    @staticmethod
    def Decision(X_train, y_train, X_test, y_test):

        classifier = DecisionTreeClassifier(
            criterion='entropy',
            random_state=0
        )

        classifier.fit(X_train, y_train)

        accuracy, report, cm = RFE_class.cm_prediction(
            classifier,
            X_test,
            y_test
        )

        return accuracy

    # =========================
    # Random Forest
    # =========================
    @staticmethod
    def random(X_train, y_train, X_test, y_test):

        classifier = RandomForestClassifier(
            n_estimators=10,
            criterion='entropy',
            random_state=0
        )

        classifier.fit(X_train, y_train)

        accuracy, report, cm = RFE_class.cm_prediction(
            classifier,
            X_test,
            y_test
        )

        return accuracy

    # =========================
    # Final Result DataFrame
    # =========================
    @staticmethod
    def rfe_classification(
            acclog,
            accsvml,
            accsvmnl,
            accknn,
            accnav,
            accdes,
            accrf):

        rfedataframe = pd.DataFrame(
            index=['Logistic', 'SVC', 'Random', 'DecisionTree'],
            columns=['Logistic', 'SVMl', 'SVMnl',
                     'KNN', 'Navie', 'Decision', 'Random']
        )

        for number, idx in enumerate(rfedataframe.index):

            rfedataframe.loc[idx, 'Logistic'] = acclog[number]
            rfedataframe.loc[idx, 'SVMl'] = accsvml[number]
            rfedataframe.loc[idx, 'SVMnl'] = accsvmnl[number]
            rfedataframe.loc[idx, 'KNN'] = accknn[number]
            rfedataframe.loc[idx, 'Navie'] = accnav[number]
            rfedataframe.loc[idx, 'Decision'] = accdes[number]
            rfedataframe.loc[idx, 'Random'] = accrf[number]

        return rfedataframe

    # =========================
    # Main Result Function
    # =========================
    @staticmethod
    def Result():

        # Load Dataset
        dataset1 = pd.read_csv("prep.csv")

        df2 = pd.get_dummies(dataset1, drop_first=True)

        indep_X = df2.drop('classification_yes', axis=1)

        dep_Y = df2['classification_yes']

        # RFE Features
        rfelist, selected_features = RFE_class.rfeFeature(
            indep_X,
            dep_Y,
            3
        )

        # Accuracy Lists
        acclog = []
        accsvml = []
        accsvmnl = []
        accknn = []
        accnav = []
        accdes = []
        accrf = []

        # Training Loop
        for i in rfelist:

            X_train, X_test, y_train, y_test = RFE_class.split_scaler(
                i,
                dep_Y
            )

            acclog.append(
                RFE_class.logistic(X_train, y_train, X_test, y_test)
            )

            accsvml.append(
                RFE_class.svm_linear(X_train, y_train, X_test, y_test)
            )

            accsvmnl.append(
                RFE_class.svm_NL(X_train, y_train, X_test, y_test)
            )

            accknn.append(
                RFE_class.knn(X_train, y_train, X_test, y_test)
            )

            accnav.append(
                RFE_class.Navie(X_train, y_train, X_test, y_test)
            )

            accdes.append(
                RFE_class.Decision(X_train, y_train, X_test, y_test)
            )

            accrf.append(
                RFE_class.random(X_train, y_train, X_test, y_test)
            )

        # Final Result
        result = RFE_class.rfe_classification(
            acclog,
            accsvml,
            accsvmnl,
            accknn,
            accnav,
            accdes,
            accrf
        )

        print(result)

        return result

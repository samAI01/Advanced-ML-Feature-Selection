import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, chi2

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report


class Classification:

    @staticmethod
    def selectkbest(indep_X, dep_Y, n):
        test = SelectKBest(score_func=chi2, k=n)
        fit1 = test.fit(indep_X, dep_Y)
        selectk_features = fit1.transform(indep_X)
        return selectk_features

    @staticmethod
    def split_scalar(indep_X, dep_Y):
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

    @staticmethod
    def cm_prediction(classifier, X_test, y_test):

        y_pred = classifier.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)

        Accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(y_test, y_pred)

        return classifier, Accuracy, report, cm

    @staticmethod
    def logistic(X_train, y_train, X_test, y_test):

        classifier = LogisticRegression(random_state=0)

        classifier.fit(X_train, y_train)

        return Classification.cm_prediction(classifier, X_test, y_test)

    @staticmethod
    def svm_linear(X_train, y_train, X_test, y_test):

        classifier = SVC(kernel='linear', random_state=0)

        classifier.fit(X_train, y_train)

        return Classification.cm_prediction(classifier, X_test, y_test)

    @staticmethod
    def svm_NL(X_train, y_train, X_test, y_test):

        classifier = SVC(kernel='rbf', random_state=0)

        classifier.fit(X_train, y_train)

        return Classification.cm_prediction(classifier, X_test, y_test)

    @staticmethod
    def Navie(X_train, y_train, X_test, y_test):

        classifier = GaussianNB()

        classifier.fit(X_train, y_train)

        return Classification.cm_prediction(classifier, X_test, y_test)

    @staticmethod
    def knn(X_train, y_train, X_test, y_test):

        classifier = KNeighborsClassifier(
            n_neighbors=5,
            metric='minkowski',
            p=2
        )

        classifier.fit(X_train, y_train)

        return Classification.cm_prediction(classifier, X_test, y_test)

    @staticmethod
    def Decision(X_train, y_train, X_test, y_test):

        classifier = DecisionTreeClassifier(
            criterion='entropy',
            random_state=0
        )

        classifier.fit(X_train, y_train)

        return Classification.cm_prediction(classifier, X_test, y_test)

    @staticmethod
    def random(X_train, y_train, X_test, y_test):

        classifier = RandomForestClassifier(
            n_estimators=10,
            criterion='entropy',
            random_state=0
        )

        classifier.fit(X_train, y_train)

        return Classification.cm_prediction(classifier, X_test, y_test)

    @staticmethod
    def selectk_Classification(
        acclog,
        accsvml,
        accsvmnl,
        accknn,
        accnav,
        accdes,
        accrf
    ):

        dataframe = pd.DataFrame(
            index=['ChiSquare'],
            columns=[
                'Logistic',
                'SVMl',
                'SVMnl',
                'KNN',
                'Navie',
                'Decision',
                'Random'
            ]
        )

        for number, index in enumerate(dataframe.index):

            dataframe.loc[index, 'Logistic'] = acclog[number]
            dataframe.loc[index, 'SVMl'] = accsvml[number]
            dataframe.loc[index, 'SVMnl'] = accsvmnl[number]
            dataframe.loc[index, 'KNN'] = accknn[number]
            dataframe.loc[index, 'Navie'] = accnav[number]
            dataframe.loc[index, 'Decision'] = accdes[number]
            dataframe.loc[index, 'Random'] = accrf[number]

        return dataframe


# ---------------- MAIN PROGRAM ---------------- #
    def result():
        dataset1 = pd.read_csv("Prep.csv")
        
        df2 = dataset1.copy()
        
        df2 = pd.get_dummies(df2, drop_first=True)
        
        # Updated pandas syntax
        indep_X = df2.drop('classification_yes', axis=1)
        
        dep_Y = df2['classification_yes']
        
        # Feature selection
        kbest = Classification.selectkbest(indep_X, dep_Y, 5)
        
        # Accuracy lists
        acclog = []
        accsvml = []
        accsvmnl = []
        accknn = []
        accnav = []
        accdes = []
        accrf = []
        
        # Train test split
        X_train, X_test, y_train, y_test = Classification.split_scalar(
            kbest,
            dep_Y
        )
        
        # Logistic Regression
        classifier, Accuracy, report, cm = Classification.logistic(
            X_train,
            y_train,
            X_test,
            y_test
        )
        
        acclog.append(Accuracy)
        
        # SVM Linear
        classifier, Accuracy, report, cm = Classification.svm_linear(
            X_train,
            y_train,
            X_test,
            y_test
        )
        
        accsvml.append(Accuracy)
        
        # SVM Non Linear
        classifier, Accuracy, report, cm = Classification.svm_NL(
            X_train,
            y_train,
            X_test,
            y_test
        )
        
        accsvmnl.append(Accuracy)
        
        # KNN
        classifier, Accuracy, report, cm = Classification.knn(
            X_train,
            y_train,
            X_test,
            y_test
        )
        
        accknn.append(Accuracy)
        
        # Naive Bayes
        classifier, Accuracy, report, cm = Classification.Navie(
            X_train,
            y_train,
            X_test,
            y_test
        )
        
        accnav.append(Accuracy)
        
        # Decision Tree
        classifier, Accuracy, report, cm = Classification.Decision(
            X_train,
            y_train,
            X_test,
            y_test
        )
        
        accdes.append(Accuracy)
        
        # Random Forest
        classifier, Accuracy, report, cm = Classification.random(
            X_train,
            y_train,
            X_test,
            y_test
        )
        
        accrf.append(Accuracy)
        
        # Final Result
        result = Classification.selectk_Classification(
            acclog,
            accsvml,
            accsvmnl,
            accknn,
            accnav,
            accdes,
            accrf
        )
        
        print(result)
        return 
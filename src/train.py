from data import Data_prep

from sklearn.svm import SVC
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score

import mlflow 

# import wandb
# from wandb.sklearn import plot_precision_recall, plot_feature_importances
# from wandb.sklearn import plot_class_proportions, plot_learning_curve, plot_roc


class train():
    def __init__(self):
        self.Data = Data_prep()

    def parameters(self):
        tuned_parameters =  [{'kernel': ['rbf'], 'gamma': [1e-2, 1e-3, 1e-4, 1e-5],
                 'C': [0.001, 0.10, 0.1, 10, 25, 50, 100, 1000]},
                {'kernel': ['sigmoid'], 'gamma': [1e-2, 1e-3, 1e-4, 1e-5],
                 'C': [0.001, 0.10, 0.1, 10, 25, 50, 100, 1000] },{'kernel': ['linear'], 'C': [0.001, 0.10, 0.1, 10, 25, 50, 100, 1000]}]
        return tuned_parameters
    


    def training(self):

        mlflow.autolog()

        mlflow.set_experiment("2ème essaie de MLFlow")

        with mlflow.start_run():
            

            df_final = self.Data.preparation()

            y = df_final["Survived"]
            col = df_final.columns.drop("Survived")
            X = df_final[col]

            kf = KFold(n_splits=5, shuffle=True, random_state= 17)
            splits = kf.split(X)

            tuned_parameters = self.parameters()

            # mlflow.log_params(tuned_parameters)

            accuracies = []
            best_params = []

            for i, (tran_index, test_index) in enumerate(splits):
                print(f"Split : {i+1}")

                X_train, y_train = X.iloc[tran_index], y.iloc[tran_index]
                X_test, y_test = X.iloc[test_index], y.iloc[test_index]

                SVM = GridSearchCV(SVC(), tuned_parameters, cv=2, scoring='accuracy')

                SVM.fit(X_train,y_train)

                svm_predict = SVM.predict(X_test)

                acc = accuracy_score(y_test, svm_predict)
                
                accuracies.append(acc)
                best_params.append(SVM.best_params_)

            
            # start a new wandb run and add your model hyperparameters
            # wandb.init(project='my-awesome-project', config=SVM.best_params_)

            # # Add additional configs to wandb
            # wandb.config.update({"train_len" : len(X_train),
            #                     "test_len" : len(X_test)})

            # # log additional visualisations to wandb
            # plot_class_proportions(y_train, y_test, "Survived")
            # plot_learning_curve(SVM, X_train, y_train)
            # plot_roc(y_test, svm_predict, "Survived")
            # plot_precision_recall(y_test, svm_predict, "Survived")
            # plot_feature_importances(SVM)

        # [optional] finish the wandb run, necessary in notebooks
        # wandb.finish()
        


# spliting using kfold and training the model


if __name__ == '__main__' :
    train = train()
    train.training()








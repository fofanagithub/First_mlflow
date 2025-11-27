import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def quantille(df, column=None):
    df_clean = df.copy()

    # Si aucune colonne spécifique n'est donnée, on applique au numérique
    if column is None:
        cols = df_clean.select_dtypes(include=['number']).columns
    else:
        cols = [column]

    for col in cols:
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)

        iqr = q3 - q1

        l = q1 - 1.5 * iqr
        g = q3 + 1.5 * iqr

        df_clean = df_clean[(df_clean[col] >= l) & (df_clean[col] <= g)]

    return df_clean


class Data_prep:
    def __init__(self, file_path="../data/titanic.csv"):
        self.file_path = file_path

    def preparation(self):
        df = pd.read_csv(self.file_path)

        # Encodage de la colonne Sex
        df["Sex"] = df["Sex"].map({'male': 1, 'female': 2})

        # Suppression de la colonne Name
        df.drop(columns="Name", inplace=True)

        # Nettoyage des outliers
        df = quantille(df)

        # Suppression de la colonne Parents/Children Aboard
        df.drop("Parents/Children Aboard", axis=1, inplace=True)

        # Transform Age en catégories
        df["Age"] = pd.cut(
            df["Age"],
            bins=[0, 17, 46, 100],
            labels=["child", "adult", "old"],
            right=False
        )

        # One-hot encoding pour toutes les colonnes sauf Fare et Survived
        col = df.columns.drop(["Fare", "Survived"])
        df_final = pd.get_dummies(
            data=df,
            prefix_sep="_",
            drop_first=False,
            columns=col,
            dtype=int
        )

        # Scaling de Fare
        minmax_scaler = MinMaxScaler()
        df_final["Fare"] = minmax_scaler.fit_transform(df_final[["Fare"]])

        return df_final


if __name__ == '__main__':
    prep = Data_prep()
    data = prep.preparation()
    print(data.head())

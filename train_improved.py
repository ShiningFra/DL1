import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import mlflow
import mlflow.tensorflow

# 1. Chargement et Découpage des données (Ex 1)
# Utilisation de 90% pour l'entraînement et 10% pour la validation 
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalisation et Reshaping
x_train_full = x_train_full.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

# Split manuel : 54 000 images pour train, 6 000 pour validation [cite: 78-84]
x_val = x_train_full[54000:]
y_val = y_train_full[54000:]
x_train = x_train_full[:54000]
y_train = y_train_full[:54000]

# 2. Configuration des optimiseurs à tester (Ex 3) [cite: 114-118]
optimizers_dict = {
    'SGD_with_momentum': keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'RMSprop': 'rmsprop',
    'Adam': 'adam'
}

def build_model(optimizer_obj):
    model = keras.Sequential([
        # Entrée + Couche Dense avec Régularisation L2 (Ex 2) [cite: 99, 137]
        layers.Dense(512, activation='relu', input_shape=(784,),
                     kernel_regularizer=regularizers.l2(0.001)),
        
        # Batch Normalization (Ex 4) [cite: 138]
        layers.BatchNormalization(),
        
        # Dropout (Ex 2) [cite: 139]
        layers.Dropout(0.2),
        
        # Couche de Sortie
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(optimizer=optimizer_obj,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# 3. Boucle d'expérimentation avec MLflow [cite: 120-132]
for opt_name, optimizer in optimizers_dict.items():
    with mlflow.start_run(run_name=f"Optimizer_Comparison_{opt_name}"):
        print(f"Entraînement en cours : {opt_name}...")
        
        model = build_model(optimizer)
        
        # Log des hyperparamètres [cite: 128]
        mlflow.log_param("optimizer_name", opt_name)
        mlflow.log_param("l2_reg", 0.001)
        mlflow.log_param("dropout", 0.2)
        
        # Entraînement
        history = model.fit(
            x_train, y_train,
            epochs=5,
            batch_size=128,
            validation_data=(x_val, y_val),
            verbose=1
        )
        
        # Évaluation finale sur le Test Set [cite: 129]
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        mlflow.log_metric("final_test_accuracy", test_acc)
        
        # Sauvegarde du modèle dans MLflow
        mlflow.tensorflow.log_model(model, f"model_{opt_name}")

print("\nExpérimentations terminées. Utilisez 'mlflow ui' pour comparer les résultats.")
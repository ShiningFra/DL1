# 🧠 Deep Learning Engineering — TP MNIST

Travaux Pratiques de **Deep Learning Engineering**  
**ENSPY — Département Génie Informatique (5GI)**

---

## 🔗 Liens importants

* 📂 **Repository GitHub**
  [https://github.com/ShiningFra/DL1](https://github.com/ShiningFra/DL1)

* 📄 **Rapport Overleaf (LaTeX)**
  [https://www.overleaf.com/read/ffnshdvfvybz#e7cdbb](https://www.overleaf.com/read/ffnshdvfvybz#e7cdbb)

---

---

## 📌 Présentation du projet

Ce projet s’inscrit dans le cadre des Travaux Pratiques de **Deep Learning Engineering**.  
Il couvre l’ensemble du **cycle de vie d’un modèle de Deep Learning**, depuis la conception et l’entraînement jusqu’au déploiement en production.

Le cas d’étude choisi est la **classification des chiffres manuscrits MNIST** à l’aide d’un réseau de neurones *fully-connected* implémenté avec **TensorFlow / Keras**.

---

## 🎯 Objectifs pédagogiques

- Comprendre les fondements du Deep Learning
- Implémenter un modèle de classification avec Keras
- Suivre les expérimentations avec **MLflow**
- Versionner le projet avec **Git & GitHub**
- Déployer le modèle via une **API Flask**
- Conteneuriser l’application avec **Docker**
- Découvrir les bases du **CI/CD et du monitoring**

---

## 🏗️ Architecture du projet

```

├── train_model.py        # Entraînement du modèle + MLflow
├── app.py                # API Flask pour les prédictions
├── mnist_model.h5        # Modèle entraîné
├── README.md             # Documentation du projet

````

---

## 🚀 Entraînement du modèle

```bash
python train_model.py
````

* Jeu de données : **MNIST**
* Optimiseur : **Adam**
* Fonction de perte : `sparse_categorical_crossentropy`
* Suivi des expériences : **MLflow**

---

## 🌐 API de prédiction

L’API expose un endpoint `POST /predict` permettant de prédire un chiffre à partir d’une image vectorisée.

### Exemple de requête

```json
{
  "image": [0, 0, 0, ..., 255]
}
```

### Lancer l’API

```bash
python app.py
```

---

## 🐳 Conteneurisation avec Docker

```bash
docker build -t mnist-api .
docker run -p 5000:5000 mnist-api
```

---

## 📊 Suivi des expériences (MLflow)

```bash
mlflow ui
```

Interface accessible par défaut sur :
👉 [http://localhost:5000](http://localhost:5000)


## 👨‍🎓 Auteur

* Étudiant : **5e année Génie Informatique (5GI)**
* École : **ENSPY — Université de Yaoundé I**

---

## 👨‍🏫 Encadrants

* Louis Fippo Fitime

---

## 🏁 Conclusion

Ce projet met en pratique les concepts clés du **Deep Learning Engineering**, en intégrant des bonnes pratiques industrielles telles que le versionnement, le suivi des modèles, la conteneurisation et le déploiement.

---

⭐ *N’hésitez pas à laisser une étoile si ce projet vous a été utile !*

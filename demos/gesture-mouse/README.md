# Démonstration de souris gestuelle

Le [guide de passation](../../docs/PASSATION.md) explique les raccourcis selon le mode, les mesures et les limites. Dans cette fenêtre, **D** ouvre le clavier sur bureau. Les commandes suivantes ouvrent directement les variantes du clavier, à exécuter séparément.

```powershell
uv run --locked --python 3.11 python mouse_demo.py --desk --camera 0
uv run --locked --python 3.11 python mouse_demo.py --desk-two --camera 0
uv run --locked --python 3.11 python mouse_demo.py --desk-test
```

Le mode Windows facultatif est séparé de ces exercices. Voir les [consignes de contrôle réel](../../docs/PASSATION.md#souris-windows).

Ouvrez PowerShell dans ce dossier. Avec Python 3.11 et uv, téléchargez une fois le modèle officiel de suivi des mains, puis démarrez la caméra de votre choix.

```powershell
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile hand_landmarker.task
uv run --locked --python 3.11 python mouse_demo.py --camera 0
```

Pour choisir une autre webcam, utilisez le numéro indiqué par `list-cameras` dans le projet principal.

- **1 — Clics.** Visez en déplaçant la main. Pincez puis relâchez le pouce et l’index pour un clic gauche. Faites deux pincements au même endroit pour un double-clic. Pour un clic droit, pincez pouce et majeur avec l’index écarté.
- **2 — Glisser.** Pincez la carte, déplacez la main, puis relâchez dans le cadre.
- **3 — Défiler.** Formez un V avec l’index et le majeur tendus et les autres doigts repliés. Gardez le pouce à l’écart, puis montez ou descendez la main.
- **4 — Sélection.** Pincez dans le fond vide et étirez le rectangle pour sélectionner les fichiers simulés.

Espace met les commandes en pause. R remet à zéro les exercices et les mesures de prévision. Échap ferme la fenêtre. Les gestes agissent uniquement dans la démo. Les seuils de reconnaissance restent à évaluer sur de vraies sessions.

## Curseur fluide et curseur original

La démo démarre avec le curseur fluide (`fluid_mouse.py`). **F** passe au curseur original (`mouse_gestures.py`) et inversement.

- La paume déplace le curseur et les doigts servent seulement à cliquer. Le pincement ne décale donc plus la visée.
- La main peut rester détendue. Fermez le poing pour lever le curseur, replacez la main, puis rouvrez-la, comme une souris que l’on soulève.
- Le déplacement est relatif et accéléré, comme sur un pavé tactile. De petits gestes suffisent.
- Le lissage dépend de la vitesse (filtre One Euro, Casiez et al., 2012) : fort à l’arrêt, faible en mouvement.
- L’écran affiche des positions intermédiaires entre deux images de la caméra (30 par seconde).
- **+** et **-** règlent la vitesse du curseur pour la session.
- Une perte de suivi de moins de 0,2 s est ignorée, même pendant un glisser.
- Le défilement est continu et continue un instant après le geste.

### Démarrer, puis passer sur le PC

`start.bat`, à la racine du projet, ouvre la démo. Entraînez-vous, puis appuyez sur **W** ou cliquez sur **Sur mon PC** (la main peut le faire) pour piloter Windows.

**Deux mains ouvertes**, tenues une demi-seconde, passent de la souris aux signes. Le même geste revient à la souris. Il fonctionne dans la démo et sur le PC. Baissez une main après le changement.

### Piloter tout Windows : souris, signes et clavier

Pour ouvrir ce mode sans passer par la démo :

```powershell
uv run --locked --python 3.11 python mouse_demo.py --windows-fluid --camera 0
```

Une petite barre reste au premier plan sans jamais prendre le focus. Elle a trois modes. Cliquez sur leur nom dans la barre ou appuyez sur **F9** pour passer au suivant.

- **Souris.** Montrez la paume ouverte pendant 1 s pour prendre la main. Les clics et les glisser agissent sur le vrai bureau. Le contrôle se met en pause si la main disparaît 1,5 s, si la vraie souris bouge ou avec F8. Pour reprendre, fermez ou retirez la main, puis montrez de nouveau la paume. Seul l’écran principal est couvert.
- **Signes.** Chaque signe tenu s’écrit dans l’application active. Cliquez d’abord dans le champ voulu. La main ouverte pendant 3 s revient à la souris. F8 met la saisie en pause.
- **Clavier.** Un clavier AZERTY s’affiche sous la barre. La main reste la souris : pointez une touche et pincez. Les mots proposés se cliquent aussi, et la vraie souris fonctionne.

Le bouton **Entrée** de la barre valide une recherche ou passe à la ligne. **Échap** ferme GhostDesk, quelle que soit l’application active. Windows refuse la saisie dans les applications lancées en administrateur.

### Comparer les deux curseurs

```powershell
uv run --locked --python 3.11 python mouse_demo.py --compare --camera 0
```

Chaque curseur reçoit les dix mêmes cibles. Espace lance une série et **O** inverse l’ordre. Alternez l’ordre d’une personne à l’autre, car la seconde série profite de l’entraînement. Les temps et les clics ratés s’ajoutent à `results/cibles.csv`, sans image ni nom.

## Apprendre et tester les gestes

La démo démarre avec les règles géométriques. La vignette montre les 21 points et les écarts du pouce à l’index et au majeur, divisés par la largeur de la paume.

1. Appuyez sur **A**. Gardez la même main, face à la caméra, et attendez la fin du chargement.
2. Prenez la pose indiquée et appuyez brièvement sur **Espace**. Tenez la pose jusqu’au changement de consigne. Si le suivi est interrompu, reprenez la prise en cours. **A** annule la session.
3. Réalisez quatre prises d’entraînement puis quatre de test, dans l’ordre affiché. Le SVM apprend sur les quatre premières. Le score sur quatre et la matrice de confusion dans le terminal portent sur les quatre dernières.
4. Le libellé sous la vignette indique la prédiction du SVM. **M** change la méthode qui commande les exercices. Le bandeau supérieur indique la méthode active. **S** enregistre ou remplace le profil dans `results/gestures.npz` (mesures numériques, aucune image). Au prochain démarrage, ce fichier sert à reconstruire le classifieur. Le contrôle démarre toujours en mode règles.
5. **P** affiche la position prévue dans 120 ms par une croix jaune. Comparez l’erreur moyenne à celle d’un curseur supposé immobile. Faites une translation régulière puis un arrêt brusque.

La [fiche pédagogique](../../GhostDesk_Sujet_1.md) explique le protocole et ses limites.

## Clavier par signes, inspiré de l’ASL

**L** ouvre ce clavier depuis la démo. Pour l’ouvrir directement :

```powershell
uv run --locked --python 3.11 python mouse_demo.py --asl --camera 0
```

Ce n’est pas l’alphabet officiel de la langue des signes américaine. Les lettres faciles viennent de l’ASL. Les autres ont un signe plus simple :

| Lettre | Signe |
|---|---|
| M, N | trois ou deux doigts vers le bas, comme les jambes de la lettre |
| P | main à plat, doigts vers le bas |
| Q | index vers le bas |
| J | auriculaire sur le côté |
| X | main à plat sur le côté |
| T | pouce levé |
| U | index et auriculaire levés |
| Z | pouce, index et majeur |
| R | index et majeur levés, croisés ou non |

- **Lettre.** Copiez un signe du tableau et gardez-le immobile 0,6 s. L’anneau se remplit, puis la lettre s’écrit une seule fois.
- **Lettre double.** Glissez la main sur le côté sans changer de signe.
- **Espace :** main ouverte. Gardez-la une seconde de plus pour écrire le premier mot proposé. Les touches **1–3** choisissent aussi un mot.
- **Effacer :** pouce vers le bas. Gardez-le pour effacer plusieurs lettres.
- **Corriger.** Si une lettre est mal reconnue, faites le signe et tapez la bonne lettre sur le clavier. Le modèle apprend votre main en quelques secondes. Seuls les points de la main sont enregistrés, dans `results/asl_personnel.npz`.

Le classifieur est un petit réseau de neurones (128 unités), entraîné au démarrage sur 7 129 mains réduites à 21 points. Les signes tournés (J, M, N, P, Q, X) sont obtenus en faisant pivoter des mains connues.

Résultats image par image, sur des photos absentes de l’entraînement évalué (HaGRID était alors partagé en deux moitiés) :

| Photos de test | Images | Bonne réponse |
|---|---|---|
| Lettres reprises de l’ASL, autre jeu de photos | 2 089 | 91 % |
| Signes tournés, même jeu (N et Q en partie tournés par calcul) | 672 | 94 % |
| Inconnus filmés chez eux (HaGRID) | 1 109 | 88 % |

Points de la main (`asl_points.npz`, sous licence CC BY-SA 4.0) : [ASLNow!](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) (MIT), [ASL Static Landmarks v1](https://huggingface.co/datasets/Siruyy/asl-static-landmarks-v1) (CC BY 4.0) et [HaGRID](https://github.com/hukenovs/hagrid) (CC BY-SA 4.0). Les points ont été recentrés et mis à l’échelle.

## Clavier intégré à la souris

En mode webcam, **K** ouvre le clavier à pointage manuel. **G** lance le regard avec validation manuelle. Téléchargez au préalable le modèle de visage indiqué dans la section « Test du regard » pour utiliser G.

1. En mode regard, appuyez sur Espace et suivez les points jaunes sans bouger la fenêtre. Le score sur neuf reste visible pendant la saisie. **R** recommence le calibrage.
2. Visez un groupe puis une lettre. À chaque étape, pincez le pouce et l’index, puis séparez-les. Espace valide aussi la case surlignée. Pour écrire « salut », choisissez QSDFG puis S et appuyez sur **1** si « salut » est proposé en premier.
3. **1–3** complètent le mot, **Retour arrière** annule le groupe ou supprime une lettre. **K** et **G** changent de mode sans effacer le texte. **Échap** revient à la souris. Les mesures de calibrage restent en mémoire pendant cette session.

## Simulation et tests

Si la caméra est indisponible, utilisez une séquence de points artificiels en boucle. Elle passe par les règles et les quatre exercices, sans exécuter MediaPipe ni le SVM. Espace suspend la simulation.

```powershell
uv run --locked --python 3.11 python mouse_demo.py --replay
```

Pour exécuter les tests sans caméra, utilisez la commande suivante.

```powershell
uv run --locked --python 3.11 python -m unittest discover -v
```

## Clavier AZERTY par trajectoire

Depuis ce dossier, lancez d’abord l’essai à la souris. Ce mode démarre sans caméra ni modèle.

```powershell
uv run --locked --python 3.11 python swipe_keyboard.py
```

Maintenez le bouton gauche et traversez les centres des touches d’un mot, par exemple **S → A → L → U → T**. Relâchez pour afficher trois propositions. Cliquez sur une proposition ou utilisez **1**, **2** ou **3** pour l’insérer dans la ligne de texte. Un clic sur une seule touche saisit une lettre. Retour arrière efface un caractère et Échap ferme le clavier.

Pour reproduire le même essai avec la webcam, téléchargez d’abord le modèle si nécessaire avec la commande en haut de cette page. Sélectionnez l’identifiant indiqué par `list-cameras`.

```powershell
uv run --locked --python 3.11 python swipe_keyboard.py --camera 0
```

Pointez avec l’index et appuyez sur **Espace** pour commencer la trace. Déplacez la main ouverte, puis appuyez de nouveau sur Espace pour terminer. Vous pouvez aussi pincer pouce et index sur la première touche, déplacer la main en gardant le pincement, puis relâcher sur la dernière touche. Une perte de suivi annule la trace. Pour comparer les modes, essayez **salut**, **bonjour**, **merci** et **café**. Tracez les lettres non accentuées pour les mots accentués.

Tracez un mot à la fois. Pour **je suis**, tracez **J → E**, validez, puis tracez **S → U → I → S**. **Entrée** accepte le premier candidat. **Autodidacte** figure aussi dans le lexique.

Le lexique de départ est dans `words_fr.txt`. Le décodeur compare la forme de la trace et ses extrémités aux trajectoires du lexique, avec un peu de souplesse autour des virages. Le bandeau propose jusqu’à trois mots suffisamment proches. Si aucune proposition ne correspond, retracez le mot ou saisissez-le lettre par lettre.

## Saisie directe à deux mains

```powershell
uv run --locked --python 3.11 python swipe_keyboard.py --camera 0 --two-hands
```

Dans l’image miroir, gardez la main qui pointe à droite et la main qui valide à gauche. Utilisez `--point-left` pour inverser les rôles. Visez avec l’index. Quand la touche est surlignée, rapprochez brièvement le pouce, l’index et le majeur de l’autre main, puis rouvrez-la. La fermeture inscrit un caractère et le maintien ne le répète pas. Évitez de croiser les mains. Le prototype permet notamment de saisir **j’espère dragon**, avec des boutons pour l’apostrophe, é, è, l’espace et l’effacement.

En cas de perte de suivi, présentez de nouveau les deux mains et rouvrez la main de validation. Mesurez la vitesse et les erreurs en essayant d’abord quelques lettres, puis des mots entiers.

## Saisie directe à une main

```powershell
uv run --locked --python 3.11 python swipe_keyboard.py --camera 0 --pinch-keys
```

Visez avec l’index et pincez avec le pouce pour valider la touche surlignée. Le curseur reste dans le rectangle du clavier. Il se fige dès que les deux doigts se rapprochent, puis suit de nouveau l’index quand ils se séparent. Un pincement maintenu saisit un seul caractère. Vous pouvez saisir des lettres, une apostrophe, é, è, une espace, ou effacer un caractère.

## Test du regard

```powershell
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile face_landmarker.task
uv run --locked --python 3.11 python gaze_pilot.py --camera 0
```

Avec le visage bien éclairé et la tête stable, cliquez dans la fenêtre ou appuyez sur Espace, puis suivez les points jaunes avec les yeux. Ne déplacez pas la fenêtre pendant le test. Les 17 premiers points calibrent le regard, en couvrant les bords et les coins. Trois points de recentrage permettent ensuite de corriger un décalage commun. Les neuf points d’évaluation restent indépendants. Les scores Brut et Corrigé comparent les mêmes mesures avant et après recentrage. La grille finale utilise la correction. Le programme affiche le nombre de bonnes cases, les numéros manqués et l’erreur de pointage en pixels de la fenêtre (médiane et 90ᵉ percentile). Dans la grille finale, regardez le chiffre au centre d’une case et appuyez sur Espace pour la choisir. R recommence et Échap quitte.

L’estimation est ajustée à la position du visage pendant le calibrage. Répétez la mesure si vous changez de posture ou de caméra. Le score porte sur des cases larges et ne suffit pas pour conclure sur la saisie de lettres AZERTY.

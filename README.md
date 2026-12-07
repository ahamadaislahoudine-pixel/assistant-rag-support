# Assistant RAG pour un support client : d'où viennent les erreurs ?

Un agent de support dispose de 20 politiques internes. Pour chaque ticket, un moteur de recherche TF-IDF choisit les politiques utiles, puis un modèle de langage (**Qwen2.5-0.5B-Instruct**) rédige une réponse de deux phrases en citant ses sources.

La question n'est pas seulement « la réponse est-elle bonne ? », mais **peut-on l'envoyer au client, et que corriger quand elle est fausse** : la recherche ou la génération ?

Ce projet fait suite à [recherche-procedures-support](https://github.com/ahamadaislahoudine-pixel/recherche-procedures-support), qui construisait et évaluait la brique de recherche.

## Ce que j'ai construit

- **Le prompt** (`make_messages`) : l'instruction système inchangée, puis le ticket et le texte complet des seules politiques choisies, avec leur identifiant entre crochets. Une sélection vide est signalée explicitement. Le format est identique dans toutes les conditions, pour qu'une différence de réponse ne vienne que du contenu fourni.
- **La génération** (`call_qwen`) : format de chat de Qwen, décodage glouton, 96 tokens au plus. Seuls les nouveaux tokens sont décodés, sans recopier le prompt.
- **Une trace complète par réponse** (`run_case`) : ticket, classement et scores de la recherche, politiques réellement envoyées, messages exacts, réponse brute, origine de la réponse et réglages (version du modèle, de `transformers` et de `torch`). Chaque trace reçoit une clé d'audit (empreinte SHA-256). Un jugement humain n'est réutilisé que pour une entrée et une réponse strictement identiques.
- **Une expérience appariée** : chaque ticket passe avec la première politique trouvée (bras R1), puis avec la politique de référence annotée (bras REF). Tout le reste est fixe.
- **Une grille à deux critères** : la décision (la prochaine étape est-elle la bonne ?) et la justification (chaque affirmation découle-t-elle des politiques fournies, avec une citation valide ?). Une réponse n'est acceptable que si les deux sont respectées. Les dénominateurs sont séparés pour la recherche (tickets couverts) et pour les réponses (tous les tickets).
- **Un mode rejeu** : les réponses ont été générées en direct sur Google Colab, puis enregistrées (`Session3_live_replies.json`). Le notebook les rejoue sans GPU, avec les mêmes clés d'audit.

## Résultats (réponses générées en direct par Qwen)

**Expérience appariée, 5 tickets d'entraînement**

| Bras | Référence trouvée | Décision correcte | Réponse acceptable |
|---|---|---|---|
| R1 : première politique trouvée | 3 / 4 | 2 / 5 | 1 / 5 |
| REF : politique de référence | 4 / 4 | 2 / 4 | 1 / 4 |

**Un seul changement : 3 politiques au lieu d'une**

| Configuration | Référence trouvée | Décision correcte | Réponse acceptable |
|---|---|---|---|
| k = 1 (base) | 3 / 4 | 2 / 5 | 1 / 5 |
| k = 3 | 4 / 4 | 1 / 5 | 0 / 5 |

**Deux tickets jamais vus** (configuration figée avant de les ouvrir) : 0 réponse acceptable sur 2 pour k = 1 comme pour k = 3, avec 1 décision correcte sur 2 de chaque côté.

**Citations** : aucune des 16 réponses distinctes ne cite un identifiant `[DOC-..]`, alors que l'instruction le demande.

## Ce que montre le diagnostic

- **La recherche n'explique qu'une erreur.** Sur M01, le client veut suivre la livraison d'un nouveau routeur, mais il mentionne une ancienne étiquette de retour. La recherche place la politique de retour d'équipement en premier, et la réponse parle d'étiquette de retour. Avec la bonne politique, Qwen prend la bonne direction.
- **La plupart des erreurs viennent de la génération, avec la bonne politique sous les yeux.**
  - *Seuils mal lus* : 48 heures pile sont jugées suffisantes, alors que la politique exige « more than 48 consecutive hours » (T17). Une demande arrivée 31 jours après la panne est acceptée malgré la limite « within 30 days » (M02).
  - *Politique contredite* : « You have paid twice », alors que la politique fournie dit « A pending bank authorisation does not count as a second confirmed payment » (M04).
  - *Politique ignorée* : sur H02, la bonne politique est fournie mais le modèle invente un compte piraté.
- **Plus de contexte n'est pas mieux avec un petit modèle.** Passer à 3 politiques trouve toujours la référence (4/4), mais les politiques hors sujet distraient Qwen. Sur M03, il perd sa prudence. Sur M05, il invente une valise perdue « due to a faulty router ». Résultat : 1/5 puis 0/5 réponse acceptable.
- **La recherche ne lit pas les chiffres.** Remplacer « 48 hours » par « 49 hours », ou « 31 days » par « 29 days », ne change pas le classement. Ce sont pourtant ces chiffres qui décident de l'éligibilité.

**Recommandation.** Ce système ne doit pas répondre seul au client. Avant d'utiliser un modèle plus grand, trois garde-fous simples s'imposent :
1. vérifier par du code les conditions chiffrées des politiques ;
2. rejeter toute réponse sans citation valide ;
3. faire relire toute réponse qui engage l'entreprise.

## Limites

- Le choix k = 3 a été figé d'après un premier exercice hors ligne, sur des brouillons de réponses, avant la génération en direct. Les réponses de Qwen ont ensuite montré que la base faisait mieux. Je n'ai pas modifié le choix après avoir vu les tickets de test, pour garder un test honnête.
- 7 tickets au total, et un modèle de 0,5 milliard de paramètres sur CPU. Ces résultats montrent une méthode de diagnostic, pas une performance à généraliser.
- Les jugements sont les miens, faits ticket par ticket ; chacun est justifié par une citation dans le notebook et dans `Session3_trace_audit.json`.

## Reproduire

```bash
pip install -r requirements.txt
jupyter notebook Session3_RAG_complete.ipynb
```

En local, le notebook rejoue les réponses enregistrées, en quelques secondes. Ouvert dans Google Colab avec `Lab3_Data.zip`, il recharge Qwen (environ 1 Go) et régénère toutes les réponses.

## Structure

```
.
├── Session3_RAG_complete.ipynb   # chaîne RAG, expériences, jugements, conclusion
├── Session3_live_replies.json    # réponses de Qwen enregistrées pendant l'exécution sur Colab
├── Session3_trace_audit.json     # les 20 traces, avec leurs clés d'audit et jugements
├── Lab3_Data.zip                 # politiques, tickets et références
└── requirements.txt
```

## Auteur

Islahoudine Ahamada, Master Mathématiques appliquées, Université Côte d'Azur · [LinkedIn](https://www.linkedin.com/in/ahamada-islahoudine-979ab328a/)

*TP du cours AI & Language (M2 Ingénierie Mathématique, Université Côte d'Azur, 2026-2027). Données fictives fournies par le cours.*

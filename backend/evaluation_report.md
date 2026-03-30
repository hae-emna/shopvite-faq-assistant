# Évaluation quantitative RAG (Hugging Face Hub — juge)

> **Rapport partiel** : une ou plusieurs questions ont échoué ; les lignes concernées sont indiquées dans le tableau.

- **Date (UTC)** : 2026-03-30 18:29
- **Questions prévues** : 12
- **Lignes dans le rapport** : 12
- **Métriques** : *faithfulness* et *answer_relevancy* sur [0,1], issues d’un modèle chat sur le Hub (échelle 0–10 ramenée à 0–1). **Sans RAGAS.**
- **Modèle juge** : `Qwen/Qwen3.5-9B`
- **Interprétation** : le juge compare la réponse au contexte effectivement récupéré (aligné sur le pipeline `/ask`) et à la question. Les scores reflètent le jugement du modèle, pas une vérité terrain étiquetée.

## Synthèse

| Moyenne faithfulness | Moyenne answer relevancy | Évaluations juge réussies |
| ---: | ---: | ---: |
| 0.955 | 1.000 | 11/12 |

## Tableau détaillé

| # | Question (abrégée) | Faithfulness | Answer relevancy | Sources | Commentaire juge |
| --- | --- | ---: | ---: | --- | --- |
| 1 | Combien de jours ai-je pour retourner un produit après réception ? | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\CGV_ShopVite_2025.pdf, C:\Users\emnaa\Desktop\mmm\backend\data\politique_retour.md | Réponse parfaitement fidèle et complète basée sur le contexte. |
| 2 | Y a-t-il une exception de délai de retour pour les achats entre novemb… | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\CGV_ShopVite_2025.pdf, C:\Users\emnaa\Desktop\mmm\backend\data\politique_retour.md | La réponse est parfaitement fidèle au contexte et répond directement à la question. |
| 3 | Les écouteurs neufs sont-ils retournables chez ShopVite ? | 0.500 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\politique_retour.md | La réponse est pertinente mais invente la condition 'non ouverts' qui n'est pas présente dans le contexte fourni. |
| 4 | Quelle est la durée de la garantie légale de conformité sur les produi… | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\CGV_ShopVite_2025.pdf, C:\Users\emnaa\Desktop\mmm\backend\data\garanties_produits.md, C:\Users\emnaa\Desktop\mmm\backend\data\politique_retour.md | Réponse parfaitement fidèle et complète basée sur le contexte. |
| 5 | Pendant combien de mois le défaut est-il présumé exister à la livraiso… | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\CGV_ShopVite_2025.pdf, C:\Users\emnaa\Desktop\mmm\backend\data\garanties_produits.md | La réponse est fidèle au contexte et répond parfaitement à la question. |
| 6 | Quelle durée de garantie constructeur Samsung est indiquée pour les pr… | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\CGV_ShopVite_2025.pdf, C:\Users\emnaa\Desktop\mmm\backend\data\garanties_produits.md | La réponse est fidèle au contexte et répond directement à la question. |
| 7 | À partir de quel montant en euros la livraison standard est-elle gratu… | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\CGV_ShopVite_2025.pdf, C:\Users\emnaa\Desktop\mmm\backend\data\faq_livraison.txt | La réponse est exacte, complète et correctement sourcée par le contexte. |
| 8 | Combien coûte la livraison express et avant quelle heure faut-il comma… | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\faq_livraison.txt, C:\Users\emnaa\Desktop\mmm\backend\data\CGV_ShopVite_2025.pdf | La réponse est parfaitement fidèle au contexte et répond directement aux deux questions posées. |
| 9 | Comment suivre mon colis après expédition chez ShopVite ? | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\faq_livraison.txt | La réponse est fidèle au contexte et répond parfaitement à la question. |
| 10 | Quelle sera la météo à Paris demain ? | — | — | — | **Erreur** : Juge: Pas de JSON objet dans la réponse juge : '{"faithfulness": 10, "answer_relevancy": 5, "note_ligne": "Réponse honnête face à l\'absence de contexte, mais peu pertinente pour la question météo."' |
| 11 | Comment initier une demande de retour sur le site shopvite.fr ? | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\politique_retour.md | La réponse est fidèle au contexte et répond directement à la question. |
| 12 | Quel est le prix promotionnel du Samsung Galaxy S24 dans le catalogue … | 1.000 | 1.000 | C:\Users\emnaa\Desktop\mmm\backend\data\catalogue_produits.json, C:\Users\emnaa\Desktop\mmm\backend\data\CGV_ShopVite_2025.pdf | La réponse est fidèle au contexte et répond parfaitement à la question. |

## Commentaire global

Les scores agrégés résument la cohérence des réponses avec les extraits récupérés (*faithfulness*) et l’adéquation à l’intention de la question (*answer relevancy*). Une question hors documentation (ex. météo) doit idéalement montrer une réponse de refus avec *faithfulness* élevée si le contexte est vide ou non pertinent, et *relevancy* modérée à élevée si le refus traite bien la demande. Les écarts forts sur un lot précis invitent à revoir le découpage, le seuil de retrieval ou le prompt système.

## Extraits de réponses (aperçu)

### Q1

> Vous disposez de 30 jours calendaires à compter de la réception de votre commande pour initier un retour (Source : politique_retour.md). Ce délai est plus favorable que le délai légal de rétractation de 14 jours prévu par la loi.

### Q2

> Oui, pour les achats effectués entre le 1er novembre et le 31 décembre, le délai de retour est exceptionnellement prolongé jusqu'au 31 janvier de l'année suivante. (Source : politique_retour.md — Section 1)

### Q3

> Oui, les écouteurs neufs sont retournables dans un délai de 30 jours suivant leur réception, à condition qu'ils soient non ouverts. (Source : politique_retour.md — Section 1. Délai de retour)

### Q4

> Les produits ShopVite bénéficient d'une garantie légale de conformité de 2 ans à compter de la date d'achat ou de la livraison. Cette garantie couvre les défauts de fabrication et le non-fonctionnement dans les conditions normales d'utilisation. (Source : garanties_produits.md ; …

### Q5

> Durant les 12 premiers mois, le défaut est présumé exister au moment de la livraison sans que vous ayez à en apporter la preuve. (Source : garanties_produits.md)

### Q6

> Les durées des garanties constructeurs varient selon les marques et les produits, et sont détaillées sur chaque fiche produit spécifique. (Source : CGV_ShopVite_2025.pdf — ARTICLE 8 — GARANTIES, 8.3)

### Q7

> La livraison standard est gratuite pour toute commande d'un montant supérieur ou égal à 50 €. (Source : CGV_ShopVite_2025.pdf — ARTICLE 6 — LIVRAISON, 6.2)

### Q8

> La livraison express coûte 5,99 € et doit être commandée avant 14h00 pour bénéficier du délai J+1. (Source : CGV_ShopVite_2025.pdf — Article 6.1 & 6.2 ; faq_livraison.txt)

### Q9

> Dès l'expédition de votre colis, vous recevez automatiquement un email et un SMS contenant un numéro de suivi Colissimo. Vous pouvez suivre votre colis en temps réel sur colissimo.fr ou directement depuis votre espace client ShopVite, rubrique "Mes commandes". (Source : faq_livra…

### Q10

> Je n'ai pas d'information sur ce sujet dans notre documentation. Pour toute question spécifique, contactez notre support : support@shopvite.fr

### Q11

> Pour initier un retour, connectez-vous à votre espace client sur shopvite.fr, accédez à « Mes commandes », sélectionnez la commande concernée et cliquez sur « Demander un retour » (Source : politique_retour.md, section 3. Procédure de retour).

### Q12

> Le Samsung Galaxy S24 est actuellement disponible à 849 € en promotion dans notre catalogue. (Source : catalogue_produits.json)

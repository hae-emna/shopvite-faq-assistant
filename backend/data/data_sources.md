# data_sources.md — Origine du corpus ShopVite

## Méthode de création

Le corpus a été entièrement généré de manière synthétique pour représenter de façon réaliste les documents d'une boutique en ligne d'électronique fictive (ShopVite). Chaque fichier a été conçu pour couvrir un domaine précis du support client e-commerce, en s'inspirant des structures réelles de documents utilisés par des acteurs comme Fnac, Darty ou Amazon FR.

---

## Fichiers du corpus

| Fichier | Format | Contenu | Nb tokens estimés |
|---|---|---|---|
| politique_retour.md | Markdown | Politique de retour complète : délais, conditions, procédure, remboursements | ~700 |
| faq_livraison.txt | Texte brut | FAQ livraison : délais, zones, suivi, cas particuliers (10 Q/R) | ~650 |
| garanties_produits.md | Markdown | Garanties légales, constructeurs, extension ShopVite+ | ~750 |
| catalogue_produits.json | JSON structuré | Fiche technique de 6 produits (smartphones, casque, PC, TV, tablette) | ~900 |
| conditions_generales.txt | Texte brut | CGV complètes : commande, paiement, livraison, rétractation, données | ~950 |

**Total corpus : ~4 000 tokens**

---

## Couverture thématique

- ✅ Retours et remboursements
- ✅ Livraison et suivi de commande
- ✅ Garanties (légale, constructeur, extension)
- ✅ Comparaison de produits (6 références)
- ✅ Paiement et commande
- ✅ Données personnelles et litiges
- ❌ Promotions en cours (non couvert — hors-scope volontaire pour tester la gestion out-of-scope)
- ❌ Programme de fidélité (non couvert — idem)

---

## Choix de formats multiples

L'utilisation de formats variés (Markdown, TXT, JSON) est intentionnelle et sert deux objectifs :

1. **Tester la robustesse du pipeline d'ingestion** face à des formats hétérogènes
2. **Refléter la réalité** : en entreprise, les documents de support client coexistent rarement dans un format unique

---

## Limites connues du corpus

- Corpus volontairement petit (~4 000 tokens) : suffisant pour valider le pipeline, insuffisant pour un usage en production réel
- Données 100% fictives : prix, disponibilités et contacts ne correspondent à aucune entreprise réelle
- Pas de données multilingues : uniquement en français
- Pas de données temporelles dynamiques (stocks en temps réel, promotions actives)

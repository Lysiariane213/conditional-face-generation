"""Interface de demonstration : generation et manipulation de visages.

Quatre onglets qui correspondent aux fonctionnalites demandees par le sujet :
generer selon des attributs, decliner une identite sur un attribut, interpoler,
et melanger les styles.

Le modele est charge une seule fois au demarrage, jamais a chaque clic. A 128
pixels un visage sort en quelques millisecondes, donc la generation est
instantanee a l'usage.

Usage :
    python app.py
    python app.py --checkpoint checkpoints/stylegan/v1/step_0078125.pt --port 7861
"""

from __future__ import annotations

import argparse
import random

import gradio as gr
import numpy as np
from PIL import Image

from src.config import (
    AGE_GROUPS,
    AGE_LABELS_FR,
    GENDER_LABELS_FR,
    GENDERS,
    RACE_LABELS_FR,
    RACES,
    describe,
)
from src.studio import FaceStudio

AGE_CHOICES = [(AGE_LABELS_FR[name], index) for index, name in enumerate(AGE_GROUPS)]
GENDER_CHOICES = [(GENDER_LABELS_FR[name], index) for index, name in enumerate(GENDERS)]
RACE_CHOICES = [(RACE_LABELS_FR[name], index) for index, name in enumerate(RACES)]

AXIS_CHOICES = [("Age", "age"), ("Genre", "gender"), ("Origine", "race")]

TRUNCATION_INFO = (
    "Vers 1 : visages varies mais parfois bancals. Vers 0,3 : visages plus "
    "propres mais qui se ressemblent. Nos mesures montrent que ce reglage "
    "n'affecte pas l'obeissance aux attributs."
)

NOTICE = """
### A propos

Modele **StyleGAN2-ADA conditionnel** entraine sur FairFace, 128 x 128 pixels,
FID de **9,07** contre 37,4 pour la baseline cGAN. Fidelite aux attributs
mesuree par un classifieur independant : **97 %** du plafond atteignable sur le
genre, 92 % sur l'age, 88 % sur l'origine.

La resolution native du generateur est **128 x 128**. Les images sont agrandies
pour l'affichage par interpolation de Lanczos : cela adoucit les contours, cela
n'ajoute aucun detail.

> Tous les visages produits ici sont **entierement synthetiques**. Ils ne
> representent aucune personne reelle et ne doivent pas etre presentes comme des
> photographies. Le modele reproduit par construction les biais du jeu de
> donnees dont il est issu.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demonstrateur de generation")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/stylegan/v1/step_0078125.pt"
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument(
        "--display",
        type=int,
        default=512,
        help="cote d'affichage en pixels. Le modele genere en 128 : au-dela, "
        "c'est un agrandissement, pas du detail supplementaire",
    )
    return parser.parse_args()


def enlarge(image: np.ndarray, size: int) -> np.ndarray:
    """Agrandit pour l'affichage, avec un filtre de Lanczos.

    A 128 pixels, une image affichee a sa taille native est minuscule sur un
    ecran moderne et donne une impression de mauvaise qualite qui n'a rien a voir
    avec le modele. On agrandit donc, en etant clair sur ce que cela signifie :
    l'interpolation lisse les contours, elle n'invente aucun detail. La
    resolution reelle du generateur reste 128.
    """
    if image.shape[0] >= size:
        return image
    return np.asarray(
        Image.fromarray(image).resize((size, size), Image.LANCZOS)
    )


def build_interface(studio: FaceStudio, display: int = 512) -> gr.Blocks:
    thumbnail = max(display // 2, 128)

    def big(image: np.ndarray) -> np.ndarray:
        return enlarge(image, display)

    def strip(images: list[np.ndarray], labels: list[str]):
        return [(enlarge(image, thumbnail), label) for image, label in zip(images, labels)]

    def attribute_inputs(prefix: str, defaults: tuple[int, int, int] = (1, 1, 0)):
        age = gr.Dropdown(AGE_CHOICES, value=defaults[0], label="{}Age".format(prefix))
        gender = gr.Dropdown(
            GENDER_CHOICES, value=defaults[1], label="{}Genre".format(prefix)
        )
        race = gr.Dropdown(
            RACE_CHOICES, value=defaults[2], label="{}Origine".format(prefix)
        )
        return age, gender, race

    def on_generate(age, gender, race, seed, psi):
        condition = (int(age), int(gender), int(race))
        main = studio.generate(condition, int(seed), float(psi))
        others = studio.variations(
            condition, [int(seed) + offset for offset in range(1, 9)], float(psi)
        )
        return (
            big(main),
            [enlarge(image, thumbnail) for image in others],
            describe(*condition),
        )

    def on_decline(axis, age, gender, race, seed, psi):
        condition = (int(age), int(gender), int(race))
        images, values = studio.attribute_row(int(seed), axis, condition, float(psi))
        labels = {
            "age": AGE_LABELS_FR,
            "gender": GENDER_LABELS_FR,
            "race": RACE_LABELS_FR,
        }[axis]
        return strip(images, [labels.get(value, value) for value in values])

    def percentages(count: int) -> list[str]:
        return ["{:.0%}".format(index / (count - 1)) for index in range(count)]

    def on_morph_attribute(
        age_a, gender_a, race_a, age_b, gender_b, race_b, seed, steps, psi
    ):
        images = studio.morph_attribute(
            int(seed),
            (int(age_a), int(gender_a), int(race_a)),
            (int(age_b), int(gender_b), int(race_b)),
            int(steps),
            float(psi),
        )
        return strip(images, percentages(len(images)))

    def on_morph_identity(age, gender, race, seed_a, seed_b, steps, psi):
        images = studio.morph_identity(
            (int(age), int(gender), int(race)),
            int(seed_a),
            int(seed_b),
            int(steps),
            float(psi),
        )
        return strip(images, percentages(len(images)))

    def on_style_mix(age, gender, race, seed_a, seed_b, cutoff, psi):
        condition = (int(age), int(gender), int(race))
        return (
            big(studio.generate(condition, int(seed_a), float(psi))),
            big(
                studio.style_mix(
                    condition,
                    condition,
                    int(seed_a),
                    int(seed_b),
                    int(cutoff),
                    float(psi),
                )
            ),
            big(studio.generate(condition, int(seed_b), float(psi))),
        )

    def shuffle() -> int:
        return random.randint(0, 10**6)

    with gr.Blocks(title="Generation de visages avec controle d'attributs") as demo:
        gr.Markdown(
            "# Generation de visages photo-realistes\n"
            "Choisissez des attributs, obtenez un visage qui n'existe pas."
        )

        with gr.Tab("Generer"):
            with gr.Row():
                with gr.Column(scale=1):
                    age, gender, race = attribute_inputs("")
                    with gr.Row():
                        seed = gr.Number(value=7, precision=0, label="Graine")
                        dice = gr.Button("Au hasard", scale=0)
                    psi = gr.Slider(
                        0.2, 1.0, value=0.7, step=0.05,
                        label="Realisme contre diversite",
                        info=TRUNCATION_INFO,
                    )
                    generate = gr.Button("Generer", variant="primary")
                with gr.Column(scale=1):
                    output = gr.Image(label="Visage genere", height=display)
                    caption = gr.Textbox(label="Commande envoyee au modele")
            gallery = gr.Gallery(
                label="Huit autres personnes pour la meme commande",
                columns=8,
                height=190,
            )
            gr.Markdown(
                "La graine choisit *qui* est la personne, les menus choisissent "
                "*quelles* sont ses caracteristiques. Meme commande et graine "
                "differente : une autre personne du meme profil."
            )

            dice.click(shuffle, outputs=seed)
            generate.click(
                on_generate,
                [age, gender, race, seed, psi],
                [output, gallery, caption],
            )

        with gr.Tab("Une personne, un attribut qui change"):
            gr.Markdown(
                "La meme personne declinee sur toutes les valeurs d'un attribut. "
                "C'est ici que le controle conditionnel se voit le mieux : chaque "
                "vignette correspond a une commande explicite, et seul l'attribut "
                "choisi varie."
            )
            with gr.Row():
                axis = gr.Radio(AXIS_CHOICES, value="age", label="Attribut a decliner")
                d_seed = gr.Number(value=7, precision=0, label="Graine")
                d_psi = gr.Slider(0.2, 1.0, value=0.7, step=0.05, label="Realisme")
            with gr.Row():
                d_age, d_gender, d_race = attribute_inputs("Base : ")
            decline = gr.Button("Decliner", variant="primary")
            d_gallery = gr.Gallery(label="Declinaison", columns=7, height=230)

            decline.click(
                on_decline,
                [axis, d_age, d_gender, d_race, d_seed, d_psi],
                d_gallery,
            )

        with gr.Tab("Interpolation"):
            gr.Markdown(
                "Transition continue dans l'espace des styles. Les etapes "
                "intermediaires ne correspondent a **aucune commande possible** : "
                "il n'existe pas de tranche « 35 ans » a demander au modele. Ce "
                "sont des visages obtenus en interpolant entre deux styles."
            )
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Entre deux commandes, personne inchangee**")
                    a_age, a_gender, a_race = attribute_inputs("Depart : ", (0, 1, 0))
                    b_age, b_gender, b_race = attribute_inputs("Arrivee : ", (4, 1, 0))
                    with gr.Row():
                        i_seed = gr.Number(value=7, precision=0, label="Graine")
                        i_steps = gr.Slider(3, 16, value=9, step=1, label="Etapes")
                    i_psi = gr.Slider(0.2, 1.0, value=0.7, step=0.05, label="Realisme")
                    morph_a = gr.Button("Interpoler les attributs", variant="primary")
                with gr.Column():
                    gr.Markdown("**Entre deux personnes, commande inchangee**")
                    j_age, j_gender, j_race = attribute_inputs("")
                    with gr.Row():
                        j_seed_a = gr.Number(value=7, precision=0, label="Visage A")
                        j_seed_b = gr.Number(value=107, precision=0, label="Visage B")
                    j_steps = gr.Slider(3, 16, value=9, step=1, label="Etapes")
                    j_psi = gr.Slider(0.2, 1.0, value=0.7, step=0.05, label="Realisme")
                    morph_i = gr.Button("Interpoler les visages", variant="primary")
            i_gallery = gr.Gallery(label="Transition", columns=9, height=200)

            morph_a.click(
                on_morph_attribute,
                [a_age, a_gender, a_race, b_age, b_gender, b_race, i_seed, i_steps, i_psi],
                i_gallery,
            )
            morph_i.click(
                on_morph_identity,
                [j_age, j_gender, j_race, j_seed_a, j_seed_b, j_steps, j_psi],
                i_gallery,
            )

        with gr.Tab("Melange de styles"):
            gr.Markdown(
                "Les styles sont injectes etage par etage, du plus grossier au "
                "plus fin. On prend les premiers etages d'un visage et les "
                "derniers d'un autre : le resultat garde la **pose et la forme** "
                "du premier, et prend la **carnation et la texture** du second. "
                "Deplacez la coupure pour voir basculer l'un dans l'autre."
            )
            with gr.Row():
                m_age, m_gender, m_race = attribute_inputs("")
            with gr.Row():
                m_seed_a = gr.Number(value=7, precision=0, label="Structure")
                m_seed_b = gr.Number(value=17, precision=0, label="Apparence")
                m_cutoff = gr.Slider(
                    1, studio.num_ws - 1, value=8, step=1,
                    label="Etage de coupure (sur {})".format(studio.num_ws),
                )
                m_psi = gr.Slider(0.2, 1.0, value=0.7, step=0.05, label="Realisme")
            mix = gr.Button("Melanger", variant="primary")
            with gr.Row():
                m_left = gr.Image(label="Structure", height=display // 2)
                m_out = gr.Image(label="Melange", height=display // 2)
                m_right = gr.Image(label="Apparence", height=display // 2)

            mix.click(
                on_style_mix,
                [m_age, m_gender, m_race, m_seed_a, m_seed_b, m_cutoff, m_psi],
                [m_left, m_out, m_right],
            )

        gr.Markdown(NOTICE)

    return demo


def main() -> None:
    args = parse_args()
    studio = FaceStudio(args.checkpoint)
    print(
        "StyleGAN2-ADA {} pas, {} px, {} etages de styles, sur {}".format(
            studio.bundle.step, studio.res, studio.num_ws, studio.device
        )
    )
    build_interface(studio, args.display).launch(
        server_port=args.port, share=args.share, inbrowser=True
    )


if __name__ == "__main__":
    main()

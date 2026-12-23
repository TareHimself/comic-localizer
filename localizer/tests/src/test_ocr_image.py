import numpy as np
from comic_localizer.pipelines.ocr_image import text_on_flat_color

PAPER = (240, 200, 210)
OTHER_INK = (10, 200, 30)
SIZE = (60, 60)


def section_with_other_text() -> tuple[np.ndarray, np.ndarray]:
    section = np.full((*SIZE, 3), PAPER, np.uint8)
    other = np.zeros(SIZE, np.uint8)
    other[:, :35] = 255
    section[other > 0] = OTHER_INK
    return section, other


def test_other_text_around_most_of_the_letters_does_not_give_the_color():
    section, other = section_with_other_text()
    own = np.zeros(SIZE, np.uint8)
    own[25:35, 25:35] = 255
    other[own > 0] = 0

    image = text_on_flat_color(section, own, other)

    assert (image[own == 0] == PAPER).all()
    assert np.array_equal(image[own > 0], section[own > 0])


def test_a_box_without_own_text_takes_its_color_from_outside_other_text():
    section, other = section_with_other_text()

    image = text_on_flat_color(section, np.zeros(SIZE, np.uint8), other)

    assert (image == PAPER).all()


def test_a_box_that_only_holds_other_text_is_white():
    section, _ = section_with_other_text()

    image = text_on_flat_color(
        section, np.zeros(SIZE, np.uint8), np.full(SIZE, 255, np.uint8)
    )

    assert (image == 255).all()


def test_letters_that_leave_no_paper_get_the_color_of_their_edge():
    section = np.full((*SIZE, 3), PAPER, np.uint8)
    section[20:40, 20:40] = 0
    own = np.full(SIZE, 255, np.uint8)
    own[0, :] = 0

    image = text_on_flat_color(section, own, np.zeros(SIZE, np.uint8))

    assert (image[0] == PAPER).all()

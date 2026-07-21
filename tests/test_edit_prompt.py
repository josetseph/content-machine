from content_machine.edit_prompt_builder import build_edit_instruction
from content_machine.models import Scene


def test_build_edit_instruction_anime():
    scene = Scene(
        id=1,
        start=0.0,
        end=12.0,
        narration="n",
        action="surveying a patchwork landscape of fields",
        location="open farmland grid",
        camera="wide shot from the side",
        characters=["Farmer Mybrow"],
    )
    style = {"name": "anime"}
    chars = {"Farmer Mybrow": "middle-aged farmer in a blue shirt and brown pants"}
    text = build_edit_instruction(scene, style, chars, "Farmer Mybrow")
    assert "reference image" in text.lower()
    assert "anime" in text.lower()
    assert "patchwork landscape" in text.lower()
    assert "open farmland grid" in text.lower()

from cvsuite.eda.core.sections import group_folders


def test_groups_never_share_a_folder() -> None:
    folders = group_folders(["a b", "a_b", "a/b", "кот", "狗", "a b"])

    assert len(folders) == 5
    assert len(set(folders.values())) == 5

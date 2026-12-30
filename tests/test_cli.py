from office_anc.__main__ import _SingleInstance


def test_only_one_copy_of_a_command_at_a_time():
    first = _SingleInstance("test-guard")
    assert first.acquired
    second = _SingleInstance("test-guard")
    assert not second.acquired
    second.close()
    first.close()
    third = _SingleInstance("test-guard")
    assert third.acquired
    third.close()

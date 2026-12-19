from streamlit.testing.v1 import AppTest


def check():
    a = AppTest.from_file("app.py", default_timeout=120).run()
    assert not a.exception, a.exception
    a.selectbox[0].select("Scratch Transformer").run()
    a.button[0].click().run()
    assert not a.exception and not a.error, (a.exception, a.error)
    assert len(a.dataframe[0].value) == 5
    a.text_area[0].input("  ").run()
    a.button[0].click().run()
    assert a.warning and not a.dataframe
    a.button[2].click().run()
    a.selectbox[0].select("Compare all three").run()
    a.button[0].click().run()
    assert not a.exception and not a.error, (a.exception, [e.value for e in a.error])
    print(a.dataframe[0].value)
    assert a.dataframe[0].value.shape[1] == 5
    assert len(a.session_state["last"][2]) == 3
    for result in a.session_state["last"][2].values():
        assert abs(sum(result["scores"].values()) - 1) < 1e-5
    print("Streamlit UI checks passed")


if __name__ == "__main__":
    check()

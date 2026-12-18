import streamlit as st

pg = st.navigation([
    st.Page("app.py", title="Correlación Macro", default=True),
    st.Page("pages/2_Opciones_BTC.py", title="Opciones BTC"),
    st.Page("pages/3_Macro_Opciones.py", title="Macro × Opciones"),
])
pg.run()

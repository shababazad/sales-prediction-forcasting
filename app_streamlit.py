import streamlit as st
import pandas as pd
import joblib
from datetime import timedelta
from features import create_features

st.set_page_config(page_title='Sales Forecast', layout='wide')

st.title('Predictive $ales Forecasting')


uploaded = st.file_uploader('Kindly upload your dataset or the system will use it`s default dataset', type=['csv'])

if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    st.info('No file uploaded — using built-in sample.')
    from data_generator import generate_sales
    df = generate_sales(days=365)


df['date'] = pd.to_datetime(df['date'])

st.sidebar.header('Forecast')
n_days = st.sidebar.number_input('Forecast days', min_value=1, max_value=90, value=14)

if st.sidebar.button('Predict!'):
    
    model_bundle = joblib.load('model.joblib')
    model = model_bundle['model']
    features = model_bundle['features']

    
    df_feat = create_features(df)

   
    st.subheader('Historical sales (last 100 rows)')
    st.line_chart(df.set_index('date')['sales'].tail(100))

   
    last_row = df.sort_values('date').iloc[-1:]
    last_date = pd.to_datetime(last_row['date'].values[0])

    temp = df.copy()
    temp['date'] = pd.to_datetime(temp['date'])

    future_rows = []
    for i in range(n_days):
        next_date = (temp['date'].max() + pd.Timedelta(days=1)).date()
        temp = pd.concat([temp, pd.DataFrame([{'date': next_date, 'sales': temp['sales'].iloc[-1]}])], ignore_index=True)
        temp['date'] = pd.to_datetime(temp['date'])
        
        temp_feat = create_features(temp)
        row = temp_feat.iloc[-1:][features]
        pred = model.predict(row)[0]
        temp.at[temp.index[-1], 'sales'] = pred
        
        future_rows.append({'date': next_date, 'predicted sales': float(pred)})

    
    fut_df = pd.DataFrame(future_rows)
    st.subheader('Forecast')
    st.table(fut_df)
    
    
    st.line_chart(pd.concat(
        [df.set_index('date')['sales'][-90:], fut_df.set_index('date')['predicted sales']], axis=0
    ))
else:
    st.write('Your Future sales predictions on the basis of your past sales will be shown below :-')

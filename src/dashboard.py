import sys
import subprocess
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from forecasting import load, series, evaluate, OUT, ROOT, ready
import config as cfg

st.set_page_config(page_title='Аналитика розничных продаж', layout='wide')
CAT={'FOODS':'Продукты','HOBBIES':'Товары для хобби','HOUSEHOLD':'Товары для дома'}
MONTHS=['янв','фев','мар','апр','май','июн','июл','авг','сен','окт','ноя','дек']
NAMES={'sales':'Продажи, шт.','week_start':'Начало недели','cat_id':'Категория','store_id':'Магазин','state_id':'Штат','avg_price':'Средняя цена','min_price':'Минимальная цена','max_price':'Максимальная цена','cpi_food_home':'Индекс цен на продукты','event_days':'Дни с событиями','snap_days':'Дни программы продовольственной помощи','news_sentiment':'Тональность новостей','news_total_count':'Количество новостей'}
for topic, label in [('walmart','Торговая сеть'),('food_prices','Цены на продукты'),('us_consumer','Потребительская активность')]:
    NAMES['news_'+topic+'_count']='Новости: '+label
    NAMES['news_'+topic+'_sentiment']='Тональность: '+label

def chart(fig,time=False):
    fig.update_layout(template='plotly_white',dragmode='pan',hovermode='x unified' if time else 'closest',margin=dict(l=20,r=20,t=55,b=20))
    if time: fig.update_xaxes(rangeslider_visible=True,title='Неделя')
    st.plotly_chart(fig,use_container_width=True,config={'scrollZoom':True,'displayModeBar':True,'displaylogo':False,'locale':'ru'})

def note(text):
    st.markdown('**Интерпретация:** '+text)

def table(name):
    return pd.read_csv(ROOT/'data/reports/analytics/tables'/name)

def analytics(df,cat):
    stores=st.multiselect('Магазины',sorted(df.store_id.unique()),default=sorted(df.store_id.unique()))
    dates=pd.to_datetime(df.week_start)
    period=st.date_input('Период анализа',(dates.min().date(),dates.max().date()))
    if len(period)!=2: return
    scope=df[df.store_id.isin(stores)&dates.dt.date.between(*period)].copy()
    sub=scope[scope.cat_id.eq(cat)]
    if sub.empty: st.warning('Нет данных по выбранным фильтрам.'); return
    a,b,c=st.columns(3)
    a.metric('Продажи, шт.',f'{sub.sales.sum():,.0f}'); b.metric('Недель',sub.week_start.nunique()); c.metric('Магазинов',sub.store_id.nunique())
    t1,t2,t3,t4=st.tabs(['Динамика','Сезонность','Факторы','Аномалии'])
    with t1:
        for field,title in [('cat_id','Продажи по категориям'),('state_id','Продажи по штатам'),('store_id','Продажи по магазинам')]:
            source=scope if field=='cat_id' else sub
            g=source.groupby(['week_start',field],as_index=False).sales.sum()
            if field=='cat_id': g[field]=g[field].map(CAT)
            chart(px.line(g,x='week_start',y='sales',color=field,title=title,labels=NAMES),True)
            totals=g.groupby(field).sales.sum(); note(f'Наибольший объём продаж за выбранный период: {totals.idxmax()} — {totals.max():,.0f} шт.')
        g=scope.groupby('cat_id',as_index=False).sales.sum(); g.cat_id=g.cat_id.map(CAT)
        chart(px.pie(g,names='cat_id',values='sales',hole=.45,title='Структура продаж',labels=NAMES))
        top=g.loc[g.sales.idxmax()]; note(f'Наибольшая доля продаж у категории «{top.cat_id}»: {100*top.sales/g.sales.sum():.1f}%.' if g.sales.sum() else 'Продажи отсутствуют.')
    with t2:
        st.caption('Индекс рассчитан как отношение недельных продаж к центрированному среднему за 52 недели. Уровень 100 соответствует тренду.')
        # Используем тот же алгоритм, что и 06_seasonality_month_index.png.
        y=scope.groupby(['week_start','cat_id']).sales.sum().unstack().sort_index().asfreq('W-SAT')
        ratio=y/y.rolling(52,center=True,min_periods=26).mean()*100
        mi=ratio.groupby(ratio.index.month).mean().dropna(how='all')
        if mi.empty: st.info('Для сезонного индекса требуется не менее 26 недель.')
        else:
            mi.index=[MONTHS[i-1] for i in mi.index]; mi=mi.rename(columns=CAT)
            fig=px.line(mi,markers=True,title='Сезонный индекс продаж по месяцам',labels={'index':'Месяц','value':'Сезонный индекс','variable':'Категория'}); fig.add_hline(y=100,line_dash='dash'); chart(fig)
            for col in mi:
                s=mi[col].dropna()
                if len(s): note(f'{col}: максимум — {s.idxmax()} ({s.max():.1f}), минимум — {s.idxmin()} ({s.min():.1f}). Значения выше 100 указывают на продажи выше тренда.')
    with t3:
        cols=[k for k in NAMES if k in sub and k not in ['week_start','cat_id','store_id','state_id','sales'] and pd.api.types.is_numeric_dtype(sub[k])]
        corr=sub[['sales']+cols].corr().rename(index=NAMES,columns=NAMES)
        fig=go.Figure(go.Heatmap(z=corr.values,x=corr.columns,y=corr.index,zmin=-1,zmax=1,colorscale='RdBu',reversescale=True,colorbar=dict(title='Корреляция'))); fig.update_layout(title='Корреляции факторов',height=650); chart(fig)
        r=corr['Продажи, шт.'].drop('Продажи, шт.').dropna()
        if len(r):
            k=r.abs().idxmax(); note(f'Наиболее выраженная линейная связь с продажами: {k} (r = {r[k]:+.2f}). Корреляция не доказывает причинное влияние.')
        st.caption('Эффекты событий рассчитаны аналитическим модулем для всей сети и полного периода; фильтры магазинов и дат на них не распространяются.')
        try:
            g=table('factors_events.csv'); g=g[g.cat_id.eq(cat)].copy(); g['Значимость']=np.where(g.p_value<.05,'Значимо','Не значимо')
            chart(px.bar(g,x='event_type',y='effect_pct',color='Значимость',title='Эффекты событий',labels={'event_type':'Событие','effect_pct':'Изменение продаж, %'}).add_hline(y=0))
            if len(g):
                top=g.loc[g.effect_pct.abs().idxmax()]; note(f'Наибольшее по модулю отклонение: {top.event_type} ({top.effect_pct:+.1f}%; p = {top.p_value:.3f}). '+('Связь статистически значима на уровне 5%.' if top.p_value<.05 else 'Статистическая значимость не подтверждена.'))
        except FileNotFoundError: st.info('Таблица эффектов событий отсутствует.')
    with t4:
        y=sub.groupby('week_start').sales.sum().sort_index().asfreq('W-SAT'); base=y.rolling(9,center=True,min_periods=5).median(); residual=y-base
        mad=residual.rolling(9,center=True,min_periods=5).apply(lambda a: np.nanmedian(abs(a-np.nanmedian(a))),raw=True); score=residual/(1.4826*mad.replace(0,np.nan)); mask=score.abs()>3.5
        fig=go.Figure(); fig.add_scatter(x=y.index,y=y,name='Фактические продажи'); fig.add_scatter(x=y.index,y=base,name='Базовый уровень'); fig.add_scatter(x=y.index[mask],y=y[mask],mode='markers',name='Аномалии',marker=dict(color='red',size=10)); fig.update_layout(title='Аномальные недели',yaxis_title='Продажи, шт.'); chart(fig,True)
        note(f'Выявлено {mask.sum()} аномальных недель: {((score>3.5)).sum()} выше базового уровня и {((score<-3.5)).sum()} ниже. Порог робастной оценки — 3,5. Причины отклонений требуют отдельной проверки.')
        st.dataframe(pd.DataFrame({'Продажи':y,'Базовый уровень':base,'Робастная оценка':score})[mask])

def ensure_forecast(df):
    if not ready():
        with st.spinner('Первичное обучение или обновление моделей. Результаты будут сохранены...'):
            evaluate(df)

def forecast(df,cat):
    ensure_forecast(df)
    d=series(df,cat); fc=pd.read_csv(OUT/'forecast.csv',parse_dates=['date']); val=pd.read_csv(OUT/'validation_metrics.csv'); met=pd.read_csv(OUT/'metrics.csv')
    best=val[val.category.eq(cat)].sort_values('WAPE').iloc[0].model
    if met.empty: met=val.copy()
    historical_only=d.index.max()<pd.Timestamp('2016-01-01')
    f=fc[fc.category.eq(cat)&fc.model.eq(best)].sort_values('date'); m=met[met.category.eq(cat)&met.model.eq(best)].iloc[0]
    st.subheader('Лучшая модель: '+best); st.caption('Выбор по минимальной WAPE на валидации. '+('Метрики тестового периода внутри истории 2015 года.' if historical_only else 'Метрики отдельного тестового периода.')+' Прогноз по всей сети.')
    for col,(label,value) in zip(st.columns(5),[('MAE, шт.',f'{m.MAE:,.0f}'),('RMSE, шт.',f'{m.RMSE:,.0f}'),('WAPE, %',f'{m.WAPE:.2f}'),('Смещение, шт.',f'{m.Bias:+,.0f}'),('Покрытие интервала, %',f'{m.coverage:.1f}')]): col.metric(label,value)
    fig=go.Figure(); fig.add_scatter(x=d.index[-52:],y=d.sales.iloc[-52:],name='Фактические продажи'); fig.add_scatter(x=f.date,y=f.lower,line=dict(width=0),showlegend=False); fig.add_scatter(x=f.date,y=f.upper,fill='tonexty',line=dict(width=0),name='Эмпирический интервал 95%'); fig.add_scatter(x=[d.index[-1],*f.date],y=[d.sales.iloc[-1],*f.pred],name='Прогноз',line=dict(dash='dash')); fig.update_layout(title='Прогноз продаж на четыре недели',yaxis_title='Продажи, шт.'); chart(fig,True)
    change=(f.pred.sum()/d.sales.iloc[-4:].sum()-1)*100 if d.sales.iloc[-4:].sum() else float('nan')
    note(f'Ожидаемый объём продаж — {f.pred.sum():,.0f} шт. за четыре недели; изменение к предыдущим четырём неделям: {change:+.1f}%. Ошибка WAPE — {m.WAPE:.2f}%. Интервалы отражают исторические ошибки, но не гарантируют будущего покрытия.')
    out=f[['date','horizon','pred','lower','upper']].rename(columns={'date':'Неделя','horizon':'Горизонт','pred':'Прогноз','lower':'Нижняя граница','upper':'Верхняя граница'}); st.dataframe(out,hide_index=True); st.download_button('Скачать прогноз',out.to_csv(index=False).encode('utf-8-sig'),'forecast.csv')

def loading():
    st.header('Загрузка и обновление данных')
    paths=[cfg.SALES_FILE,cfg.CALENDAR_FILE,cfg.PRICES_FILE,cfg.FRED_FILE]
    st.dataframe(pd.DataFrame([{'Источник':p.name,'Состояние':'Загружен' if p.exists() else 'Отсутствует','Размер, МБ':round(p.stat().st_size/1e6,2) if p.exists() else None} for p in paths]+[{'Источник':'The Guardian','Состояние':f'Локальных файлов: {len(list(cfg.NEWS_DIR.glob("*.csv")))}'}]),hide_index=True)
    st.caption('M5 — исторический набор до 2016 года. Обновление не создаёт новые продажи за современные даты. Для файлов больше 200 МБ можно использовать папку data/raw/m5 или увеличить лимит Streamlit.')
    files=st.file_uploader('Новые CSV-файлы M5',type=['csv'],accept_multiple_files=True)
    offline=st.checkbox('Использовать сохранённые CPI и новости (без интернета)',value=False)
    if st.button('Загрузить файлы и обновить данные',type='primary'):
        try:
            allowed={p.name:p for p in paths[:3]}
            for file in files:
                if file.name not in allowed: raise ValueError('Неизвестный файл: '+file.name)
            for file in files:
                p=allowed[file.name]; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(file.getbuffer())
            with st.spinner('Обработка данных, аналитика и автоматическое обновление моделей...'):
                before=load()
                args=[sys.executable,str(ROOT/'src/build_dataset.py'),'--mode','update']+(['--offline'] if offline else [])
                result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True)
                if result.returncode: raise RuntimeError(result.stderr[-5000:] or result.stdout[-5000:])
                after=load()
                added=len(after)-len(before)
                changed=not before.equals(after)
                if changed:
                    subprocess.run([sys.executable,str(ROOT/'src/main.py'),'--skip-build'],cwd=ROOT,check=True)
                ensure_forecast(after)
            st.success(f'Строк до: {len(before)}; после: {len(after)}; добавлено: {added}. '+('Данные изменились.' if changed else 'Данные не изменились.'))
            if not offline: st.info('Запрошено обновление внешних источников. Успех запросов проверяйте в журнале; при ошибках возможны локальные данные.')
        except Exception as e: st.error(str(e))
    if cfg.OUTPUT_CSV.exists():
        df=load(); st.write(f'Витрина: {len(df):,} строк; последняя неделя: {df.week_start.max():%d.%m.%Y}; пропусков: {df.isna().sum().sum()}')
    if cfg.LOAD_LOG_FILE.exists(): st.subheader('Журнал загрузок'); st.dataframe(pd.read_csv(cfg.LOAD_LOG_FILE).tail(30).iloc[::-1])

st.title('Прогнозно-аналитическая система розничных продаж')
if not cfg.OUTPUT_CSV.exists():
    with st.spinner('Первичная загрузка истории до конца 2015 года...'):
        subprocess.run([sys.executable,str(ROOT/'src/build_dataset.py'),'--mode','initial','--offline'],cwd=ROOT,check=True)
        subprocess.run([sys.executable,str(ROOT/'src/main.py'),'--skip-build'],cwd=ROOT,check=True)
        # Прогноз рассчитывается отдельно, чтобы аналитика открывалась сразу.
page=st.sidebar.radio('Раздел',['Аналитика','Прогноз','Загрузка данных'])
if page=='Загрузка данных': loading()
elif not cfg.OUTPUT_CSV.exists(): st.warning('Сначала загрузите данные.')
else:
    df=load(); cat=st.sidebar.selectbox('Категория',sorted(df.cat_id.unique()),format_func=lambda x:CAT.get(x,x))
    if page=='Аналитика': analytics(df,cat)
    else: forecast(df,cat)

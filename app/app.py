from flask import Flask, render_template, request, jsonify
import pandas as pd

app = Flask(__name__)

# Cargar el CSV
df = pd.read_csv('C:/Users/USUARIO/EXAMEN_FINAL/Data/inference_output/output_final.csv')

@app.route('/')
def index():
    return render_template('index.html', title="Consulta de Score Crediticio")

@app.route('/consultar', methods=['POST'])
def consultar():
    key_value = request.form['key_value']
    print(f"Consultando para el cliente con key_value: {key_value}")  # Verificamos la consulta
    
    # Buscar el cliente en el DataFrame
    result = df[df['key_value'] == key_value]
    
    if not result.empty:
        # Extraer los datos del cliente
        client_data = result.iloc[0]
        print(f"Datos encontrados: {client_data}")  # Verificamos los datos encontrados
        
        # Asignar la segmentación basada en business_value
        segmentation = calculate_segmentation(client_data['business_value'])

        data = {
            'key_value': client_data['key_value'][:8],  # Mostrar solo los primeros 8 caracteres
            'prob_compra': round(client_data['prop_compra'], 2),  # Redondear a 2 decimales
            'monto': client_data['monto'],
            'business_value': client_data['business_value'],
            'segmentation': segmentation
        }
        
        # Calcular el score final (normalizado entre 0 y 100)
        score = calculate_score(client_data['prop_compra'])
        data['score'] = round(score, 2)  # Redondear a 2 decimales
        
        print(f"Datos enviados al frontend: {data}")  # Verificamos que los datos se envíen correctamente
        return render_template('index.html', title="Consulta de Score Crediticio", client_data=data)
    else:
        print(f"No se encontró al cliente con key_value: {key_value}")  # Si no se encuentra el cliente
        return render_template('index.html', title="Consulta de Score Crediticio", error="Error al consultar el cliente.")

def calculate_score(prob_compra):
    # Score es simplemente la probabilidad multiplicada por 100
    return prob_compra * 100

def calculate_segmentation(business_value):
    if business_value < 0.25:
        return 'D'
    elif business_value < 0.50:
        return 'C'
    elif business_value < 0.75:
        return 'B'
    else:
        return 'A'

if __name__ == "__main__":
    app.run(debug=True)


import sqlite3

database_path = r"C:\Users\puru1\Downloads\breakdown car analysis dataset\dtc-database-main(Fault identification)\dtc-database-main\data\dtc_codes.db"

connection = sqlite3.connect(database_path)
cursor = connection.cursor()

code = input("Enter OBD-II fault code: ").strip().upper()
manufacturer = input("Enter car manufacturer: ").strip().upper()

cursor.execute("""
    SELECT code, manufacturer, description, is_generic
    FROM dtc_definitions
    WHERE code = ?
    AND manufacturer = ?
    AND locale = 'en'
""", (code, manufacturer))

result = cursor.fetchone()

print("\n===== OBD-II FAULT CODE DETAILS =====")

if result:
    print("Code:", result[0])
    print("Manufacturer:", result[1])
    print("Description:", result[2])
    print("Generic Code:", "Yes" if result[3] else "No")
else:
    print("Fault code not found for this manufacturer.")
    print("Please check the code and manufacturer.")

connection.close()

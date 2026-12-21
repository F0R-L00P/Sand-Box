import os
import psycopg

def get_connection():
    connection = psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
    )

    return connection

if __name__ == "__main__":
    with get_connection() as connection:
        print("Successfully connected to PostgreSQL!")

        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database(), current_user;")

            result = cursor.fetchone()

            print("Database:", result[0])
            print("User:", result[1])
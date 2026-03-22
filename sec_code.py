import os

def extract_code_for_industry(sector_industry_pair):
    """
    Extracts the 4-digit code for a given industry under a specific sector.

    Args:
        sector_industry_pair (list): A list containing sector name and industry name.

    Returns:
        str: The 4-digit code for the industry.
    """
    # Ensure input is in the correct format
    if not isinstance(sector_industry_pair, list) or len(sector_industry_pair) != 2:
        raise ValueError("Input should be a list with exactly two elements: [sector_name, industry_name]")

    sector_name, industry_name = sector_industry_pair

    # Dynamically define the file path based on the current script's directory
    base_dir = os.path.dirname(os.path.abspath(__file__))  # Get the directory of the current script
    file_path = os.path.join(base_dir, "sec-ind-code.txt")  # Construct the relative path to the file

    sector_found = False

    try:
        with open(file_path, "r") as file:
            lines = file.readlines()

        for line in lines:
            # Check for the sector
            if not sector_found and line.strip().endswith(sector_name):
                sector_found = True
            # If sector is found, check for the industry
            elif sector_found:
                if not line.startswith(" "):  # Stop if another sector starts
                    break
                code, name = map(str.strip, line.split(":"))
                if name == industry_name:
                    return code  # Return only the code (e.g., '0001')

        if not sector_found:
            raise ValueError(f"Sector '{sector_name}' not found in the file.")
        else:
            raise ValueError(f"Industry '{industry_name}' not found in the sector '{sector_name}'.")

    except FileNotFoundError:
        raise FileNotFoundError(f"File not found at path: {file_path}")
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}")
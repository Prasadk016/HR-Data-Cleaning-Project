
"""
HR Week 1: Data Collection & Preparation
Reproducible cleaning script for the simulated HR dataset.

Requirements:
    py -m pip install pandas numpy openpyxl

Usage:
    py clean_hr_data.py HR_Raw_Simulated_Data.csv
"""

import sys
import numpy as np
import pandas as pd


def clean_hr_data(df):
    """Clean and validate HR employee records."""

    data = df.copy()

    # Check that all expected columns exist.
    required_columns = [
        "Employee_ID", "Employee_Name", "Age", "Gender",
        "Department", "Job_Role", "Date_of_Joining",
        "Annual_Salary_INR", "Performance_Rating",
        "Attendance_Percent", "Job_Satisfaction", "Attrition"
    ]

    missing_columns = [
        col for col in required_columns if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing from CSV: {missing_columns}"
        )

    # 1. Normalize text and missing-value markers.
    for col in data.columns:
        if (pd.api.types.is_object_dtype(data[col].dtype)
                or isinstance(data[col].dtype, pd.StringDtype)):
            data[col] = data[col].astype("string").str.strip()
            data[col] = data[col].replace(
                ["", "nan", "NaN", "N/A", "n/a", "NULL"],
                pd.NA
            )

    # 2. Remove duplicate rows.
    data = data.drop_duplicates()

    # Employee ID is essential. Remove records without an ID.
    data = data.dropna(subset=["Employee_ID"])

    # Keep one record per employee.
    data = data.drop_duplicates(
        subset=["Employee_ID"], keep="first"
    )

    # 3. Standardize categories.
    data["Department"] = (
        data["Department"].str.title().replace({"It": "IT"})
    )

    data["Gender"] = data["Gender"].str.lower().replace({
        "female": "Female",
        "male": "Male",
        "non-binary": "Non-binary",
        "non binary": "Non-binary",
        "prefer not to say": "Prefer not to say"
    })

    data["Gender"] = data["Gender"].where(
        data["Gender"].isin([
            "Female", "Male", "Non-binary", "Prefer not to say"
        ]),
        pd.NA
    )

    data["Attrition"] = data["Attrition"].str.lower().replace({
        "yes": "Yes",
        "no": "No",
        "y": "Yes",
        "n": "No"
    })

    data["Attrition"] = data["Attrition"].where(
        data["Attrition"].isin(["Yes", "No"]),
        pd.NA
    )

    # 4. Parse mixed date formats.
    data["Date_of_Joining"] = pd.to_datetime(
        data["Date_of_Joining"],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    # Fill missing dates with the median joining date.
    if data["Date_of_Joining"].notna().sum() == 0:
        raise ValueError(
            "All joining dates are missing or invalid. "
            "Please check the raw CSV."
        )

    median_date = data["Date_of_Joining"].median()
    data["Date_of_Joining"] = (
        data["Date_of_Joining"].fillna(median_date)
    )

    # 5. Clean salary values.
    salary = (
        data["Annual_Salary_INR"]
        .astype("string")
        .str.replace(r"[₹,\s]", "", regex=True)
    )

    data["Annual_Salary_INR"] = pd.to_numeric(
        salary, errors="coerce"
    )

    # 6. Convert numeric columns.
    numeric_columns = [
        "Age",
        "Performance_Rating",
        "Attendance_Percent",
        "Job_Satisfaction"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    # Apply business rules.
    data.loc[
        ~data["Age"].between(18, 65), "Age"
    ] = np.nan

    data.loc[
        ~data["Performance_Rating"].between(1, 5),
        "Performance_Rating"
    ] = np.nan

    data.loc[
        ~data["Attendance_Percent"].between(0, 100),
        "Attendance_Percent"
    ] = np.nan

    data.loc[
        ~data["Job_Satisfaction"].between(1, 5),
        "Job_Satisfaction"
    ] = np.nan

    data.loc[
        data["Annual_Salary_INR"] <= 0,
        "Annual_Salary_INR"
    ] = np.nan

    # 7. Fill missing values.
    # Use medians for numeric columns.
    median_defaults = {
        "Age": 18,
        "Annual_Salary_INR": 1,
        "Performance_Rating": 3,
        "Attendance_Percent": 0,
        "Job_Satisfaction": 3
    }

    for col, default in median_defaults.items():
        median_value = data[col].median()
        if pd.isna(median_value):
            median_value = default

        data[col] = data[col].fillna(median_value)

    data["Age"] = data["Age"].round().astype("int64")
    data["Annual_Salary_INR"] = (
        data["Annual_Salary_INR"].round().astype("int64")
    )
    data["Performance_Rating"] = (
        data["Performance_Rating"].round().astype("int64")
    )
    data["Attendance_Percent"] = (
        data["Attendance_Percent"].round(1)
    )
    data["Job_Satisfaction"] = (
        data["Job_Satisfaction"].round().astype("int64")
    )

    # Fill categorical missing values.
    data["Employee_Name"] = (
        data["Employee_Name"].fillna("Unknown")
    )
    data["Gender"] = (
        data["Gender"].fillna("Prefer not to say")
    )
    data["Department"] = (
        data["Department"].fillna("Unassigned")
    )
    data["Job_Role"] = (
        data["Job_Role"].fillna("Unspecified")
    )
    data["Attrition"] = (
        data["Attrition"].fillna("Unknown")
    )

    # 8. Standardize data types.
    text_columns = [
        "Employee_ID", "Employee_Name", "Gender",
        "Department", "Job_Role", "Attrition"
    ]

    for col in text_columns:
        data[col] = data[col].astype("string")

    data = data.sort_values(
        "Employee_ID"
    ).reset_index(drop=True)

    # 9. Final validation.
    assert data["Employee_ID"].is_unique, (
        "Duplicate Employee IDs remain"
    )

    assert data["Age"].between(18, 65).all()
    assert data["Performance_Rating"].between(1, 5).all()
    assert data["Attendance_Percent"].between(0, 100).all()
    assert data["Job_Satisfaction"].between(1, 5).all()

    # Report missing values before final validation.
    print("\n--- MISSING VALUES REPORT ---")
    print(data.isna().sum())

    total_missing = int(data.isna().sum().sum())
    print("\nTotal missing values:", total_missing)

    assert total_missing == 0, (
        "Unexpected missing values remain"
    )

    return data


def main():
    input_file = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "HR_Raw_Simulated_Data.csv"
    )

    try:
        raw = pd.read_csv(input_file)

        print("Raw dataset loaded successfully.")
        print("Raw rows:", len(raw))

        cleaned = clean_hr_data(raw)

        output_file = "HR_Cleaned_Dataset_from_script.csv"

        cleaned.to_csv(
            output_file,
            index=False,
            date_format="%Y-%m-%d"
        )

        # Generate validation report.
        with open(
            "HR_Cleaning_Validation_from_script.txt",
            "w",
            encoding="utf-8"
        ) as f:

            f.write(f"Raw rows: {len(raw)}\n")
            f.write(f"Cleaned rows: {len(cleaned)}\n")
            f.write(
                f"Rows removed: {len(raw) - len(cleaned)}\n"
            )
            f.write(
                f"Duplicate employee IDs remaining: "
                f"{cleaned['Employee_ID'].duplicated().sum()}\n"
            )
            f.write(
                f"Missing cells remaining: "
                f"{cleaned.isna().sum().sum()}\n"
            )
            f.write("\nNumeric summary:\n")
            f.write(
                cleaned[
                    [
                        "Age",
                        "Annual_Salary_INR",
                        "Performance_Rating",
                        "Attendance_Percent",
                        "Job_Satisfaction"
                    ]
                ].describe().to_string()
            )

        print("\nSUCCESS! Data cleaning completed.")
        print("Cleaned records:", len(cleaned))
        print("Saved:", output_file)
        print("Saved: HR_Cleaning_Validation_from_script.txt")

    except Exception as error:
        print("\nERROR:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()

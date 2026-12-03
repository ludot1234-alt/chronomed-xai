from src.data_loader import load_synthetic_data

patients, admissions, diagnoses, labs, medications = load_synthetic_data()

print("Patients:", patients.shape)
print("Admissions:", admissions.shape)
print("Diagnoses:", diagnoses.shape)
print("Lab events:", labs.shape)
print("Medications:", medications.shape)

print("\nPatients")
print(patients.head())

print("\nAdmissions")
print(admissions.head())

print("\nTop diagnoses")
print(diagnoses["diagnosis_description"].value_counts().head(10))
